"""Create the incident workbooks and offline aggregate dashboard."""

from base64 import b64encode
from calendar import monthrange
from collections import Counter
from datetime import date, datetime, timedelta
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches

from incident_service import STAT_FIELDS, category_counts
from workbook_io import append_safe


DETAIL_FIELDS = (
    "接警单编号", "报警时间", "警情地址", "事件详情", "警情类别", "报警类别", "报警类型", "报警子类", "报警细类",
    "反馈内容", "处理结果", "联系电话", "案类", "专项标签", "分类标签", "命中依据", "冲突证据",
    "待复核", "人工处理", "警区", "社区民警", "地址状态", "匹配方式", "匹配置信度", "源文件", "源工作表", "源行号",
)
LEDGER_FIELDS = ("破案数", "抓获数", "追回电动车电瓶数", "挽损金额", "调解数", "反诈宣传场次", "锦旗数")
PERIOD_LABELS = ("本期", "上期", "去年同期", "环比", "同比")
ACCENT = "#1f59bf"
CANVAS = "#eff2f6"
INK = "#253140"
MUTED = "#4c5c71"
BORDER = "#c9d3df"
BAR_COLORS = ("#1f59bf", "#3685c6", "#569e95", "#a57148", "#8472ac", "#8398a8")


def save_book(book, path, sources=()):
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Excel 导出文件应使用 .xlsx 扩展名。")
    for source in map(Path, sources):
        if (path.resolve() == source.resolve() or
                (path.exists() and source.exists() and path.samefile(source))):
            raise ValueError("请选择与原始警情工作簿不同的导出位置。")
    with NamedTemporaryFile(suffix=".xlsx", dir=path.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        book.save(staged)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def style_table(sheet):
    header = sheet[1]
    for cell in header:
        cell.fill = PatternFill("solid", fgColor="1848A4")
        cell.font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center")
    sheet.row_dimensions[1].height = 22
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in range(1, sheet.max_column + 1):
        values = [str(sheet.cell(row, column).value or "") for row in range(1, min(sheet.max_row, 80) + 1)]
        sheet.column_dimensions[get_column_letter(column)].width = min(54, max(13, 2 + max(map(len, values)) * 1.25))


def detail_lines(rows):
    for record in rows:
        values = []
        for label in DETAIL_FIELDS:
            value = record.get(label, "")
            if label == "报警时间" and value:
                value = datetime.fromisoformat(value)
            elif isinstance(value, list):
                value = "；".join(value)
            elif isinstance(value, bool):
                value = "是" if value else "否"
            values.append(value)
        yield values


def export_incidents(path, rows, summary):
    book = Workbook()
    overview = book.active
    overview.title = "统计概览"
    append_safe(overview, ["指标", "数值"])
    for label, value in category_counts(rows).items():
        append_safe(overview, [label, value])
    append_safe(overview, ["待复核", sum(r["待复核"] for r in rows)])
    for status in ("自动确认", "已人工确认", "建议确认", "未识别"):
        append_safe(overview, [status, sum(r["地址状态"] == status for r in rows)])
    append_safe(overview, ["合并重复", summary["duplicate"]])
    append_safe(overview, ["合并更新", summary["updated"]])

    def details(title, data):
        sheet = book.create_sheet(title)
        append_safe(sheet, DETAIL_FIELDS)
        for line in detail_lines(data):
            append_safe(sheet, line)
            sheet.cell(sheet.max_row, 2).number_format = "yyyy-mm-dd hh:mm:ss"

    details("分类明细", rows)
    officers = book.create_sheet("各民警归属")
    append_safe(officers, ["警区", "社区民警", "警情数"])
    for (zone, officer), count in sorted(Counter((r["警区"], r["社区民警"]) for r in rows if r["警区"]).items()):
        append_safe(officers, [zone, officer, count])
    details("待人工复核", (row for row in rows if row["待复核"]))
    details("建议确认地址", (row for row in rows if row["地址状态"] == "建议确认"))
    details("完全未识别地址", (row for row in rows if row["地址状态"] == "未识别"))

    raw = book.create_sheet("原表字段")
    original_rows = [origin for row in rows for origin in row.get("原表来源", [
        (row["源文件"], row["源工作表"], row["源行号"], row["原始列"])])]
    fields = list(dict.fromkeys((name, i) for _, _, _, cells in original_rows for i, (name, _, _) in enumerate(cells)))
    append_safe(raw, ["源文件", "源工作表", "源行号", *[name for name, _ in fields]])
    for source_path, worksheet, line, cells in original_rows:
        originals = {(name, i): (value, fmt) for i, (name, value, fmt) in enumerate(cells)}
        append_safe(raw, [source_path, worksheet, line,
                          *[originals.get(field, (None, None))[0] for field in fields]])
        for column, field in enumerate(fields, 4):
            fmt = originals.get(field, (None, None))[1]
            if fmt:
                raw.cell(raw.max_row, column).number_format = fmt
    for sheet in book:
        style_table(sheet)
    save_book(book, path, summary.get("sources", ()))


def stat_key(zone, officer, category, period):
    return "\t".join((zone, officer, category, str(period)))


def rate(current, previous):
    if current is None or previous is None:
        return ""
    if previous == 0:
        return "持平" if current == 0 else "新增"
    return f"{(current - previous) / previous:+.1%}"


def stat_values(record, category, manual):
    zone, officer, *values = record
    counts = [counts.get(category, 0) if counts is not None else manual.get(stat_key(zone, officer, category, period))
              for period, counts in enumerate(values)]
    return [*counts, rate(counts[0], counts[1]), rate(counts[0], counts[2])]


def export_statistics(path, table, manual, sources=()):
    book = Workbook()
    book.active.title = "全所汇总表"
    officers = book.create_sheet("各民警表")
    labels = (*STAT_FIELDS, *sorted({label for record in table for counts in record[2:] for label in counts or {}} - set(STAT_FIELDS)))
    for sheet, records in ((book.active, table[:1]), (officers, table[1:])):
        append_safe(sheet, ["警区／单位", "社区民警", *[f"{label}_{period}" for label in labels for period in PERIOD_LABELS]])
        for record in records:
            zone, officer = record[:2]
            append_safe(sheet, [zone, officer, *[value for label in labels for value in stat_values(record, label, manual)]])
            for group, label in enumerate(labels):
                for period in range(3):
                    if record[period + 2] is None:
                        sheet.cell(sheet.max_row, 3 + group * 5 + period).fill = PatternFill("solid", fgColor="FFF2AF")
        style_table(sheet)
    save_book(book, path, sources)


def font(size, bold=False):
    directory = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "simhei.ttf"):
        path = directory / name
        if path.is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def total(value):
    return sum(value) if isinstance(value, tuple) else value


def chart_type(title):
    if title.startswith("近30天"):
        return "trend"
    if title.startswith("24小时"):
        return "hours"
    if title.startswith("类型占比"):
        return "share"
    if title.startswith("警区示意"):
        return "heat"
    return "bars"


def dashboard_image(station, page, month, banner, charts, tables):
    image = Image.new("RGB", (1920, 1080), CANVAS)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1920, 116), fill="#1848a4")
    draw.text((68, 23), f"{station}  /  {page}", fill="white", font=font(51, True))
    draw.text((1710, 45), month, fill="white", font=font(29))
    card_width = (1780 - 20 * max(len(banner) - 1, 0)) // max(len(banner), 1)
    for i, (name, value) in enumerate(banner):
        left = 70 + i * (card_width + 20)
        draw.rounded_rectangle((left, 151, left + card_width, 322), 12, fill="white", outline=BORDER, width=2)
        draw.text((left + 24, 168), name, fill=MUTED, font=font(27))
        draw.text((left + 24, 211), str(value), fill=ACCENT, font=font(48, True))
    width = (1780 - 23 * max(len(charts) - 1, 0)) // max(len(charts), 1)
    charts_bottom = 711 if tables else 988
    for i, (title, pairs) in enumerate(charts):
        left = 70 + i * (width + 23)
        draw.rounded_rectangle((left, 353, left + width, charts_bottom), 12, fill="white", outline=BORDER, width=2)
        draw.text((left + 25, 375), title, fill=INK, font=font(34, True))
        kind = chart_type(title)
        pairs = list(pairs) if kind in ("trend", "hours") else list(pairs)[:(7 if tables else 10)]
        high = max([1, *[total(n) for _, n in pairs]])
        delta = min(65, (charts_bottom - 478) // max(len(pairs), 1))
        if not pairs:
            draw.text((left + 25, 458), "本期暂无记录", fill=MUTED, font=font(30))
        if kind in ("trend", "hours") and pairs:
            floor = charts_bottom - 102
            gap = (width - 70) / (len(pairs) - (kind == "trend"))
            points = [(left + 35 + gap * i, floor - n / high * (floor - 521)) for i, (_, n) in enumerate(pairs)]
            draw.line((left + 30, floor, left + width - 28, floor), fill=BORDER, width=2)
            if kind == "trend":
                draw.line(points, fill=ACCENT, width=6, joint="curve")
                for x, y in points:
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=ACCENT)
            else:
                for i, (x, y) in enumerate(points):
                    draw.rectangle((x, y, x + gap * .72, floor),
                                   fill=BAR_COLORS[1] if i < 6 or i == 23 else ACCENT)
            draw.text((left + 21, floor + 12), pairs[0][0], fill=MUTED, font=font(19))
            draw.text((left + width - 73, floor + 12), pairs[-1][0], fill=MUTED, font=font(19))
        elif kind == "share" and pairs:
            box = (left + width / 2 - 123, 456, left + width / 2 + 123, 702)
            count = sum(n for _, n in pairs) or 1
            angle = -90
            for i, (_, n) in enumerate(pairs):
                finish = angle + 360 * n / count
                draw.pieslice(box, angle, finish, fill=BAR_COLORS[i % len(BAR_COLORS)])
                angle = finish
            draw.ellipse((box[0] + 58, box[1] + 58, box[2] - 58, box[3] - 58), fill="white")
            for i, (name, n) in enumerate(pairs[:6]):
                draw.text((left + 23, 725 + i * 33), f"{name}  {n}", fill=BAR_COLORS[i % len(BAR_COLORS)], font=font(22))
        else:
            for line, (name, n) in enumerate(pairs):
                top = 450 + line * delta
                if kind == "heat":
                    shade = ("#e8eff8", "#bfd4f0", "#90b4e8", "#4f89d2")[min(3, int(n * 4 / high))]
                    draw.rounded_rectangle((left + 22, top - 3, left + width - 24, top + 32), 7, fill=shade)
                draw.text((left + 25, top), str(name)[:11], fill=INK, font=font(21))
                track = max(width - 260, 26)
                cursor = left + 166
                if kind != "heat":
                    draw.rounded_rectangle((cursor, top + 4, cursor + track, top + 24), radius=6, fill=CANVAS)
                    for index, segment in enumerate(n if isinstance(n, tuple) else (n,)):
                        if segment:
                            length = max(1, int(segment * track / high))
                            draw.rectangle((cursor, top + 4, cursor + length, top + 24), fill=BAR_COLORS[index])
                            cursor += length
                draw.text((left + width - 70, top), f"{total(n):g}", fill=INK, font=font(20))
    if tables:
        box_width = (1780 - 23 * (len(tables) - 1)) // len(tables)
        for i, (title, header, lines) in enumerate(tables):
            left = 70 + i * (box_width + 23)
            draw.rounded_rectangle((left, 731, left + box_width, 988), 12, fill="white", outline=BORDER, width=2)
            draw.text((left + 18, 740), title, fill=INK, font=font(23, True))
            cell_width = (box_width - 36) // len(header)
            for j, record in enumerate((header, *lines[:8])):
                top = 777 + j * 22
                if j == 0:
                    draw.rectangle((left + 12, top, left + box_width - 12, top + 21), fill=CANVAS)
                for k, value in enumerate(record):
                    draw.text((left + 18 + cell_width * k, top), str(value)[:max(4, cell_width // 19)],
                              fill=INK, font=font(16, j == 0))
    draw.text((70, 1012), "警情统计  ·  月度汇总", fill=MUTED, font=font(25))
    return image.resize((3840, 2160), Image.Resampling.LANCZOS)


def chart_html(title, pairs):
    pairs = list(pairs)
    kind = chart_type(title)
    label = escape(title)
    if not pairs:
        return f'<article><h2>{label}</h2><p>本期暂无记录</p></article>'
    high = max(1, *(total(n) for _, n in pairs))
    if kind in ("trend", "hours"):
        dx = 420 / (len(pairs) - (kind == "trend"))
        points = [(14 + dx * i, 174 - n * 150 / high) for i, (_, n) in enumerate(pairs)]
        marks = '<line x1="14" y1="174" x2="440" y2="174" stroke="#c9d3df"/>'
        if kind == "trend":
            marks += '<polyline fill="none" stroke="#1f59bf" stroke-width="3" points="' + " ".join(
                f"{x:.2f},{y:.2f}" for x, y in points) + '"/>'
        for i, ((name, value), (x, y)) in enumerate(zip(pairs, points)):
            title_tag = f"<title>{escape(str(name))} · {value:g} 件</title>"
            if kind == "trend":
                marks += f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" tabindex="0" fill="#1f59bf">{title_tag}</circle>'
            else:
                color = BAR_COLORS[1] if i < 6 or i == 23 else BAR_COLORS[0]
                marks += f'<rect x="{x:.2f}" y="{y:.2f}" width="{dx*.74:.2f}" height="{max(1,174-y):.2f}" fill="{color}" tabindex="0">{title_tag}</rect>'
        axes = f'<text x="14" y="196">{escape(str(pairs[0][0]))}</text><text x="440" y="196" text-anchor="end">{escape(str(pairs[-1][0]))}</text>'
        graphic = f'<svg viewBox="0 0 454 205" role="img" aria-label="{label}">{marks}{axes}</svg>'
    elif kind == "share":
        limit = sum(n for _, n in pairs) or 1
        offset = 0
        segments = []
        for i, (name, n) in enumerate(pairs):
            end = offset + n / limit * 100
            segments.append(f"{BAR_COLORS[i % len(BAR_COLORS)]} {offset:.4f}% {end:.4f}%")
            offset = end
        graphic = f'<div class="donut" style="background:conic-gradient({",".join(segments)})"><span>{limit:g} 件</span></div>'
    else:
        lines = []
        for name, data in pairs:
            name = escape(str(name))
            value = total(data)
            if kind == "heat":
                opacity = .15 + .65 * value / high
                lines.append(f'<li class="tile" style="background:rgba(31,89,191,{opacity:.3f})"><span>{name}</span><b>{value:g}</b></li>')
            else:
                segments = "".join(f'<i style="width:{amount/high*100:.2f}%;background:{BAR_COLORS[i]}" title="{amount:g} 件"></i>'
                                   for i, amount in enumerate(data if isinstance(data, tuple) else (data,)))
                lines.append(f'<li><span>{name}</span><span class="track">{segments}</span><b>{value:g}</b></li>')
        graphic = f'<ul class="bars">{"".join(lines)}</ul>'
    detail = "".join(f'<dt>{escape(str(name))}</dt><dd>{total(n):g}</dd>' for name, n in pairs)
    return f'<article><h2>{label}</h2>{graphic}<details><summary>图表数值</summary><dl>{detail}</dl></details></article>'


def dashboard_table(title, header, data):
    columns = "".join(f"<th>{escape(name)}</th>" for name in header)
    lines = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in line) + "</tr>" for line in data)
    return f"<article><h2>{escape(title)}</h2><table><thead><tr>{columns}</tr></thead><tbody>{lines}</tbody></table></article>"


def export_dashboard(folder, ledger, station, month):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    start = date.fromisoformat(month + "-01")
    month_end = date(start.year, start.month, monthrange(start.year, start.month)[1])
    today = date.today()
    end = min(today, month_end) if today.replace(day=1) == start else month_end
    previous_end = start - timedelta(days=1)
    previous_start = previous_end.replace(day=1)
    previous_end = min(previous_end, previous_start + (end - start))
    year_start = start.replace(year=start.year - 1)
    year_end = min(date(year_start.year, year_start.month, monthrange(year_start.year, year_start.month)[1]),
                   year_start + (end - start))
    rows = ledger.query(start, end)
    last_month = ledger.query(previous_start, previous_end)
    last_year = ledger.query(year_start, year_end)
    zones = Counter(row["警区"] or "未分派" for row in rows)
    prior_zones = Counter(row["警区"] or "未分派" for row in last_month)
    per_day = Counter(row["报警时间"][:10] for row in ledger.query(end - timedelta(days=29), end))
    day_order = [end - timedelta(days=offset) for offset in range(29, -1, -1)]
    per_hour = Counter(int(row["报警时间"][11:13]) for row in rows)
    buckets = ("盗窃", "电信诈骗", "双抢", "涉黄／涉赌", "纠纷／求助", "其他")
    def bucket(row):
        primary = row.get("案类")
        if primary in ("入室盗窃", "扒窃", "盗窃车内财物", "盗窃"):
            return "盗窃"
        if primary in ("电信诈骗", "双抢"):
            return primary
        if primary in ("涉黄", "涉赌"):
            return "涉黄／涉赌"
        if any(word in row.get("警情类别", "") for word in ("纠纷", "求助")):
            return "纠纷／求助"
        return "其他"
    share = Counter(bucket(row) for row in rows)
    structure = Counter((row["警区"] or "未分派", bucket(row)) for row in rows)
    by_zone = sorted(set(zones) | set(prior_zones), key=lambda zone: (-zones[zone], zone))
    night = sum(count for hour, count in per_hour.items() if hour < 6 or hour == 23)
    disputes = [row for row in rows if "纠纷" in row.get("警情类别", "")]
    resolved = sum(bool(row.get("反馈内容") or row.get("处理结果")) for row in disputes)
    fresh = ledger.query(end - timedelta(days=6), end)[-8:][::-1]
    recent = [(row["报警时间"][5:10], row["警区"] or "未分派", bucket(row),
               "有处置反馈" if row.get("反馈内容") or row.get("处理结果") else "待反馈") for row in fresh]
    service = ledger.setting("service:" + month, {})
    pages = (
        ("总览", [("累计警情", ledger.count()), ("本月警情", len(rows)),
                  ("夜间警情", f"{night} · {night / len(rows):.1%}" if rows else "0"),
                  ("上月同期环比", rate(len(rows), len(last_month))),
                  ("去年同期同比", rate(len(rows), len(last_year)))], [
            ("近30天走势", [(day.strftime("%m-%d"), per_day[str(day)]) for day in day_order]),
            ("24小时时段", [(f"{h:02d}时", per_hour[h]) for h in range(24)]),
            ("类型占比", [(k, share[k]) for k in buckets if share[k]]),
            ("警区分布", zones.most_common())], []),
        ("警区对比", [("覆盖警区", len(zones)), ("已分派", sum(bool(row["警区"]) for row in rows)),
                      ("待复核", sum(row["待复核"] for row in rows))],
         [("警区警情量", zones.most_common()),
          ("警区案件结构", [(zone, tuple(structure[zone, k] for k in buckets)) for zone in by_zone]),
          ("警区示意热区", zones.most_common()),
          ("上月同期警区警情", prior_zones.most_common())],
         [("各警区环比", ("警区", "本期", "上月同期", "变化"),
           [(zone, zones[zone], prior_zones[zone], rate(zones[zone], prior_zones[zone])) for zone in by_zone]),
          ("各警区案类结构", ("警区", *buckets),
           [(zone, *(structure[zone, k] for k in buckets)) for zone in by_zone])]),
        ("为民服务", [(field, f"{service[field]:g}" if field in service else "待填报") for field in LEDGER_FIELDS[:4]],
         [("服务台账", [(field, service.get(field, 0)) for field in LEDGER_FIELDS[4:] if field in service]),
          ("纠纷处结", [("纠纷", len(disputes)), ("有处置反馈", resolved)]),
          ("近7天警情按日汇总", [(day.strftime("%m-%d"), per_day[str(day)]) for day in day_order[-7:]])],
         [("纠纷处结率", ("纠纷", "有处置反馈", "处结率"),
           [(len(disputes), resolved, f"{resolved / len(disputes):.1%}" if disputes else "—")]),
          ("近7天警情记录", ("日期", "警区", "类别", "处置状态"), recent)]),
    )
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333333), Inches(7.5)
    images = []
    sections = []
    for index, (name, banner, charts, tables) in enumerate(pages, 1):
        target = root / f"大屏_第{index}页_{name}.png"
        dashboard_image(station, name, month, banner, charts, tables).save(target)
        images.append(target)
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_picture(str(target), 0, 0, deck.slide_width, deck.slide_height)
        src = "data:image/png;base64," + b64encode(target.read_bytes()).decode("ascii")
        sections.append(f'<section><header><h1>{escape(station)} · {escape(name)}</h1><time>{month}</time></header>'
                        '<div class="cards">' + "".join(f'<article>{escape(key)}<strong>{escape(str(value))}</strong></article>'
                        for key, value in banner) + '</div><div class="cards">' +
                        "".join(chart_html(title, pairs) for title, pairs in charts) +
                        '</div><div class="tables">' + "".join(dashboard_table(*table) for table in tables) +
                        f'</div><details class="poster"><summary>查看打印版</summary><img src="{src}" alt="{escape(name)}"></details></section>')
    ppt = root / "平安大屏_三页.pptx"
    deck.save(ppt)
    html = root / "平安大屏_轮播.html"
    html.write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>警情月度大屏</title>
<style>body{margin:0;background:#eff2f6;color:#253140;font:16px system-ui}section{display:none}section.current{display:block}
header{display:flex;justify-content:space-between;align-items:center;padding:8px 24px;background:#1848a4;color:white}
h1{font-size:24px}h2{font-size:16px;margin:0 0 10px}article{padding:12px;background:white;border:1px solid #c9d3df;border-radius:7px;min-width:0}
.cards,.tables{display:grid;gap:10px;margin:10px 16px;grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}
article strong{display:block;font-size:25px;color:#1f59bf;margin-top:5px}
nav{text-align:center}button,summary{cursor:pointer}button{padding:7px 16px;margin:4px;color:#fff;background:#1f59bf;border:1px solid #c9d3df;border-radius:5px}
summary{color:#1848a4}img{width:100%;object-fit:contain}svg{width:100%}svg text{font-size:13px;fill:#4c5c71}
details{margin-top:6px}.poster{margin:8px 16px}dl{display:grid;grid-template-columns:1fr 4em;gap:2px 8px}dd{margin:0;text-align:right}
.bars{margin:0;padding:0;list-style:none}.bars li{display:grid;grid-template-columns:7em 1fr 2em;align-items:center;gap:6px;padding:3px}
.bars li.tile{grid-template-columns:1fr 2em;margin-bottom:3px;border-radius:4px;padding:5px 8px}
.track{border-radius:4px;overflow:hidden;display:flex;height:12px;background:#eff2f6}.track i{height:100%}
.donut{width:147px;height:147px;border-radius:50%;display:grid;place-items:center;margin:auto}
.donut span{display:grid;place-items:center;width:88px;height:88px;border-radius:50%;background:#fff}
table{width:100%;border-collapse:collapse;text-align:left;font-size:14px}th,td{padding:4px;border-bottom:1px solid #c9d3df}</style>
<main>""" + "".join(sections) + """</main><nav><button id="previous">上一页</button><button id="pause">暂停</button>
<button id="next">下一页</button><button id="fullscreen">全屏</button></nav>
<script>const slides=[...document.querySelectorAll('section')];let i=0,paused=false;
function show(){slides.forEach((s,j)=>s.classList.toggle('current',i===j))}
function step(n){i=(i+n+slides.length)%slides.length;show()}
previous.onclick=()=>step(-1);next.onclick=()=>step(1);pause.onclick=()=>{paused=!paused;pause.textContent=paused?'播放':'暂停'};
fullscreen.onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
document.onkeydown=e=>{if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1)};
setInterval(()=>{if(!paused&&!slides[i].querySelector('details[open]'))step(1)},8500);show();</script></html>""", encoding="utf-8")
    return images, ppt, html
