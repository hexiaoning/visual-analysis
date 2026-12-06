"""Dispatch analysis, local assignments, and the cumulative incident ledger."""

from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import re
import sqlite3
import subprocess

from incident_rules import (BATTERY, CATEGORIES, OTHER, PHONE, ROBBERY, SPECIALTIES, THEFT, THEFT_DETAILS,
                            choose_primary, screening_signals)
from workbook_io import CASE_FIELDS, native_fixture, normalized, read_dispatch, text, worksheets


STAT_FIELDS = ("总警情", *CATEGORIES, OTHER)
DEFAULT_PREFIXES = ("高新分局：", "高新分局:", "接警员补充", "警务平台转办")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents(
    incident_key TEXT PRIMARY KEY, alarm_time TEXT NOT NULL, revision TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS incident_alarm_time ON incidents(alarm_time);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS corrections(
    incident_key TEXT NOT NULL, revision TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY(incident_key, revision)
);
CREATE TABLE IF NOT EXISTS address_aliases(
    address TEXT PRIMARY KEY, zone TEXT NOT NULL, officer TEXT NOT NULL
);
"""


def local_home():
    if override := os.environ.get("VISUAL_ANALYSIS_INCIDENT_HOME"):
        return Path(override)
    base = os.environ.get("LOCALAPPDATA")
    return (Path(base) if base else Path.home()) / "VisualAnalysis" / "IncidentScreening"


class Ledger:
    def __init__(self, home):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.path = self.home / "incidents.sqlite3"
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(_SCHEMA)

    def connect(self):
        return sqlite3.connect(self.path, timeout=25)

    def setting(self, key, fallback=None):
        with closing(self.connect()) as db:
            result = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(result[0]) if result else fallback

    def remember(self, key, value):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, json.dumps(value, ensure_ascii=False)))

    def aliases(self):
        with closing(self.connect()) as db:
            return {a: (z, o) for a, z, o in db.execute("SELECT address,zone,officer FROM address_aliases")}

    def assign(self, address, zone, officer, rows):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO address_aliases VALUES (?,?,?)", (normalized(address), zone, officer))
            for key, payload in db.execute("SELECT incident_key,payload FROM incidents"):
                record = json.loads(payload)
                if normalized(record.get("警情地址")) == normalized(address):
                    mark_address(record, zone, officer, "已人工确认", "记忆别名", 1)
                    db.execute("UPDATE incidents SET payload=? WHERE incident_key=?",
                               (json.dumps(record, ensure_ascii=False), key))
        for record in rows:
            if normalized(record["警情地址"]) == normalized(address):
                mark_address(record, zone, officer, "已人工确认", "记忆别名", 1)

    @staticmethod
    def _save(db, record):
        persistent = {key: value for key, value in record.items() if key not in ("原始列", "原表来源")}
        db.execute("INSERT OR REPLACE INTO incidents VALUES (?,?,?,?)",
                   (record["记录键"], record["报警时间"], record["版本"],
                    json.dumps(persistent, ensure_ascii=False)))

    def ingest(self, rows):
        created = updated = 0
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for record in rows:
                decision = db.execute("SELECT kind, value FROM corrections WHERE incident_key=? AND revision=?",
                                      (record["记录键"], record["版本"])).fetchone()
                if decision:
                    if decision[0] == "confirm" and decision[1] != review_signature(record):
                        record["待复核"] = True
                        record["冲突证据"].append("分类候选或冲突证据有变化，需重新确认。")
                    else:
                        apply_decision(record, *decision)
                exists = db.execute("SELECT 1 FROM incidents WHERE incident_key=?", (record["记录键"],)).fetchone()
                created += not bool(exists)
                updated += bool(exists)
                self._save(db, record)
        return created, updated

    def review(self, rows, mode, category):
        changes = []
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for row in rows:
                corrected = dict(row)
                apply_decision(corrected, mode, category)
                value = review_signature(row) if mode == "confirm" else category
                db.execute("INSERT OR REPLACE INTO corrections VALUES (?,?,?,?)",
                           (row["记录键"], row["版本"], mode, value))
                db.execute("UPDATE incidents SET payload=? WHERE incident_key=? AND revision=?",
                           (json.dumps({k: v for k, v in corrected.items() if k not in ("原始列", "原表来源")}, ensure_ascii=False),
                            row["记录键"], row["版本"]))
                changes.append((row, corrected))
        for row, corrected in changes:
            row.update(corrected)

    def query(self, start, end):
        with closing(self.connect()) as db:
            values = db.execute("SELECT payload FROM incidents WHERE alarm_time BETWEEN ? AND ? ORDER BY alarm_time",
                                (f"{start} 00:00:00", f"{end} 23:59:59"))
            return [json.loads(row[0]) for row in values]

    def count(self):
        with closing(self.connect()) as db:
            return db.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]

    def existing(self, keys):
        found = {}
        with closing(self.connect()) as db:
            for offset in range(0, len(keys), 500):
                group = keys[offset:offset + 500]
                wildcards = ",".join("?" for _ in group)
                values = db.execute(f"SELECT incident_key,payload FROM incidents WHERE incident_key IN ({wildcards})", group)
                found.update((key, json.loads(value)) for key, value in values)
        return found


def record_keys(record):
    identifier = record["接警单编号"]
    origin = "|".join(map(str, (record["源文件"], record["源工作表"], record["源行号"])))
    key = "id:" + identifier if identifier else "row:" + sha256(os.fsencode(origin)).hexdigest()
    evidence = [record[field] for field in ("事件详情", "警情类别", "报警类别", "报警类型", "报警子类",
                                            "报警细类", "反馈内容", "处理结果")]
    version = sha256(json.dumps(evidence, ensure_ascii=False).encode()).hexdigest()
    return key, version


def review_signature(record):
    evidence = [record["分类标签"], record["命中依据"],
                [reason for reason in record["冲突证据"] if reason != "分类候选或冲突证据有变化，需重新确认。"]]
    return sha256(json.dumps([sorted(values) for values in evidence], ensure_ascii=False).encode()).hexdigest()


def apply_decision(row, mode, category):
    if mode == "exclude":
        row.update(案类=OTHER, 分类标签=[], 专项标签=[], 人工处理="人工排除")
    elif mode == "rejudge":
        if category not in (*CATEGORIES, OTHER, *row["分类标签"]):
            raise ValueError("请选择有效的案类。")
        labels = [] if category == OTHER else [category]
        if category in THEFT_DETAILS or category == BATTERY:
            labels.append(THEFT)
        if category == PHONE and row["案类"] in (THEFT, ROBBERY, *THEFT_DETAILS):
            labels.append(row["案类"])
            if row["案类"] in THEFT_DETAILS:
                labels.append(THEFT)
        row.update(案类=choose_primary(labels), 分类标签=labels,
                   专项标签=[label for label in labels if label in SPECIALTIES])
        row["人工处理"] = f"人工改判为 {category}"
    else:
        row["人工处理"] = "人工确认"
    row["待复核"] = False


def read_jurisdiction(path):
    if not path:
        return []
    aliases = (("警区", "责任区", "警区名称"), ("姓名", "社区民警", "民警"), ("管辖区域", "辖区", "地址", "小区"))
    with worksheets(path) as sheets:
        for _, rows in sheets:
            for line, row in enumerate(rows, 1):
                names = [normalized(value) for value, _ in row]
                mapping = [next((names.index(key) for key in keys if key in names), None) for keys in aliases]
                if None not in mapping:
                    records = []
                    for record in rows:
                        values = [text(record[i][0]) if i < len(record) else "" for i in mapping]
                        if all(values):
                            records.append(tuple(values))
                    if records:
                        return records
                if line >= 24:
                    break
    raise ValueError("辖区表须包含警区、民警姓名、管辖区域三列，并至少有一条有效记录。")


def mark_address(row, zone="", officer="", status="未识别", method="", confidence=0):
    row.update(警区=zone, 社区民警=officer, 地址状态=status, 匹配方式=method, 匹配置信度=confidence)


class Jurisdiction:
    def __init__(self, territories, aliases):
        self.aliases = aliases
        self.places = {}
        self.officers = defaultdict(set)
        owners = defaultdict(set)
        for zone, officer, locations in territories:
            self.officers[zone].add(officer)
            for place in re.split(r"[、；;\r\n]+", locations):
                place = normalized(place)
                if place:
                    owners[place].add((zone, officer))
        self.places = {place: next(iter(assignments)) for place, assignments in owners.items() if len(assignments) == 1}

    def match(self, row):
        address = normalized(row["警情地址"])
        if address and address in self.aliases:
            mark_address(row, *self.aliases[address], "自动确认", "记忆别名", 1)
        elif address and address in self.places:
            mark_address(row, *self.places[address], "自动确认", "精确匹配", 1)
        elif address and self.places:
            contained = [place for place in self.places if len(place) >= 3 and place in address]
            if contained:
                relevant = [place for place in contained if len(place) == max(map(len, contained))]
                assignments = {self.places[place] for place in relevant}
                if len(assignments) == 1:
                    mark_address(row, *next(iter(assignments)), "建议确认", "地址包含", 0.92)
                    return
            rated = [(SequenceMatcher(None, address, place).ratio(), place)
                     for place in self.places if abs(len(address) - len(place)) < max(len(address), len(place)) / 2]
            best = max((ratio for ratio, _ in rated), default=0)
            assignments = {self.places[place] for ratio, place in rated if ratio >= best - 0.025}
            if best >= 0.76 and len(assignments) == 1:
                mark_address(row, *next(iter(assignments)), "建议确认", "地址近似", round(best, 3))
            else:
                mark_address(row)
        else:
            mark_address(row)


def native_call(exe, action, payload, folder):
    request = folder / "request.json"
    response = folder / "response.json"
    request.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    response.unlink(missing_ok=True)
    process = subprocess.run([str(exe), "--native-operation", action, "--request", str(request),
                              "--report", str(response)], timeout=180, creationflags=subprocess.CREATE_NO_WINDOW)
    if not response.is_file():
        raise RuntimeError(f"原生筛选未返回结果（退出代码 {process.returncode}）。")
    result = json.loads(response.read_text(encoding="utf-8-sig"))
    if process.returncode or not result.get("ok"):
        raise RuntimeError(result.get("error", "原生筛选请求失败。"))
    return result["result"]


def save_default_rules(exe, target):
    with TemporaryDirectory(prefix="visual-analysis-incident-") as temp:
        native_call(exe, "incident.rules", {"output": str(Path(target).resolve())}, Path(temp))


def native_signals(exe, rows, rules_path):
    with TemporaryDirectory(prefix="visual-analysis-incident-") as temp:
        folder = Path(temp)
        source = folder / "normalized.xlsx"
        for offset in range(0, len(rows), 2000):
            chunk = rows[offset:offset + 2000]
            native_fixture(source, chunk)
            request = {"source": str(source)}
            if rules_path:
                request["rules_path"] = rules_path
            result = native_call(exe, "incident.screen", request, folder)
            if result["total"] != len(chunk):
                raise RuntimeError("原生筛选返回的记录数与导入表不一致。")
            hits = {item["row"]: item for item in result["hits"]}
            yield from (hits.get(i, {}) for i in range(2, len(chunk) + 2))


def strip_prefix(value, prefixes):
    while prefix := next((p for p in prefixes if p and value.startswith(p)), ""):
        value = value[len(prefix):].lstrip(" ：:，,")
    return value


def prefix_suggestions(records, known):
    counts = Counter()
    for row in records:
        prefixes = {match.group(1) for field in ("警情地址", "事件详情")
                    if (match := re.match(r"^([^：:\d]{3,20}[局所队站])\s*[：:]", row[field]))}
        counts.update(prefixes)
    return [prefix for prefix, count in counts.most_common() if prefix not in known and count >= 3
            and count * 4 >= len(records)]


def classify_records(native_exe, ledger, paths, progress, *, rules_path="", jurisdiction_path="", column_mapping=None):
    # Keep the original workbook coordinates and contents, even when its file is reimported.
    by_key = {}
    duplicate = updated = 0
    reports = []
    for index, path in enumerate(paths, 1):
        progress(f"读取文件 {index} / {len(paths)}", 8 + int(20 * index / len(paths)))
        rows, report = read_dispatch(path, column_mapping)
        reports.append(report)
        for row in rows:
            origin = (row["源文件"], row["源工作表"], row["源行号"], row["原始列"])
            row["记录键"], row["版本"] = record_keys(row)
            previous = by_key.get(row["记录键"])
            row["原表来源"] = [*(previous["原表来源"] if previous else ()), origin]
            if previous:
                for field in CASE_FIELDS:
                    if not row[field]:
                        row[field] = previous[field]
                _, row["版本"] = record_keys(row)
                duplicate += 1
                updated += previous["版本"] != row["版本"] or previous["警情地址"] != row["警情地址"]
            by_key[row["记录键"]] = row
    rows = list(by_key.values())
    if not rows:
        raise ValueError("选中的文件没有可分析的警情。")
    stored = ledger.existing([row["记录键"] for row in rows if row["接警单编号"]])
    for row in rows:
        previous = stored.get(row["记录键"], {})
        for field in CASE_FIELDS:
            if not row[field] and previous.get(field):
                row[field] = previous[field]
        _, row["版本"] = record_keys(row)
    known = sorted({*DEFAULT_PREFIXES, *ledger.setting("prefixes", [])}, key=len, reverse=True)
    suggestions = prefix_suggestions(rows, known)
    for row in rows:
        row["警情地址"] = strip_prefix(row["警情地址"], known)
        row["事件详情"] = strip_prefix(row["事件详情"], known)
    jurisdiction = Jurisdiction(read_jurisdiction(jurisdiction_path), ledger.aliases())
    progress("分类并核对处置证据", 40)
    from selected_classifier import classify
    for row, native in zip(rows, native_signals(native_exe, rows, rules_path), strict=True):
        result = classify(row, native, screening_signals(row))
        labels = list(dict.fromkeys(result["categories"]))
        row.update(案类=choose_primary(labels), 分类标签=labels,
                   专项标签=[category for category in labels if category in SPECIALTIES],
                   待复核=result["review"], 命中依据=result["evidence"],
                   冲突证据=result["conflicts"], 人工处理="")
    progress("匹配辖区并写入累计库", 83)
    for row in rows:
        jurisdiction.match(row)
    created, refreshed = ledger.ingest(rows)
    progress("分析完成", 100)
    return rows, {"duplicate": duplicate, "updated": updated, "created": created, "refreshed": refreshed,
                  "sources": [str(Path(path).resolve()) for path in paths],
                  "reports": reports, "prefixes": suggestions, "officers": dict(jurisdiction.officers)}


def category_counts(rows):
    counts = Counter()
    for row in rows:
        counts["总警情"] += 1
        primary = row.get("案类") or OTHER
        labels = {primary, *row.get("专项标签", [])}
        if primary in THEFT_DETAILS:
            labels.add(THEFT)
        counts.update(labels)
    return {category: counts[category] for category in (*STAT_FIELDS, *sorted(set(counts) - set(STAT_FIELDS)))}


def previous_year(day):
    try:
        return day.replace(year=day.year - 1)
    except ValueError:
        return day.replace(year=day.year - 1, day=28)


def period_stats(ledger, start, end):
    start = date.fromisoformat(start)
    end = date.fromisoformat(end)
    if start > end:
        raise ValueError("开始日期须在结束日期之前。")
    periods = ((start, end), (start - (end - start) - timedelta(days=1), start - timedelta(days=1)),
               (previous_year(start), previous_year(end)))
    by_period = [ledger.query(*period) for period in periods]
    officer_keys = sorted({(r.get("警区") or "未分派", r.get("社区民警") or "未分派")
                           for rows in by_period for r in rows})
    grouped = []
    for rows in by_period:
        groups = defaultdict(list)
        for r in rows:
            groups[(r.get("警区") or "未分派", r.get("社区民警") or "未分派")].append(r)
        grouped.append(groups)
    coverage = [bool(rows) for rows in by_period]
    table = [("全所", "", *[category_counts(rows) if rows else None for rows in by_period])]
    for zone, officer in officer_keys:
        table.append((zone, officer, *[category_counts(groups.get((zone, officer), [])) if covered else None
                                       for groups, covered in zip(grouped, coverage)]))
    prefix = f"stats:{start}:{end}:"
    return periods, table, ledger.setting(prefix, {})
