"""Run a local acceptance check with synthetic dispatch data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import tkinter as tk

from openpyxl import Workbook, load_workbook
from PIL import Image
from pptx import Presentation


def book(path, columns, rows, title=""):
    workbook = Workbook()
    sheet = workbook.active
    if title:
        sheet.append([title])
    sheet.append(columns)
    for row in rows:
        sheet.append(row)
    workbook.save(path)
    return path


def verify(executable):
    component = executable.parent / "incident"
    sys.path.insert(0, str(component if (component / "main.py").is_file()
                           else Path(__file__).resolve().parents[1] / "native/incident_app"))
    from incident_reports import export_dashboard, export_incidents, export_statistics, stat_values
    from incident_service import Ledger, classify_records, period_stats, save_default_rules
    from main import IncidentApp

    with TemporaryDirectory(prefix="visual-analysis-incident-acceptance-") as temp:
        folder = Path(temp)
        ledger = Ledger(folder / "ledger")
        jurisdiction = book(folder / "辖区.xlsx", ["警区", "姓名", "管辖区域"],
                            [["甲区", "测试甲", "模拟一路"], ["乙区", "测试乙", "模拟二路"]])
        old_columns = ["接警单编号", "接警时间", "警情地址", "警情内容", "警情类别", "报警类型", "反馈", "附加字段"]
        native_columns = ["事件单编号", "报警时间", "事发地址", "报警类别", "报警类型", "报警细类", "事件详情", "处理结果"]
        initial = book(folder / "首批.xlsx", old_columns, [
            ["00000001", "2026-12-06 08:00:00", "模拟一路", "有人进屋偷东西。", "", "", "", "=2+2"],
            ["00000002", "2026-12-06T09:00:00.123", "模拟二路", "报警人手机被偷。", "", "", "", "原表字段"],
            ["00000003", "2026-12-06 10:00:00", "未知测试地点", "邻居深夜打麻将，疑似扰民。", "", "", "", ""],
            ["00000004", "2025-12-06 10:00:00", "模拟一路", "举报销售过期食品。", "", "", "", ""],
            ["00000005", "2026-11-30 20:00:00", "模拟二路", "报警称遭遇电信诈骗。", "", "", "", ""],
            ["00000006", "2026-12-06 11:00:00", "模拟一路附近", "报警称遭受持刀抢劫。", "", "", "", ""],
        ], "模拟警情总览")
        first_book = load_workbook(initial)
        cover = first_book.create_sheet("说明", 0)
        cover.append(["警情类别填写说明"])
        cover.append(["这一页只有说明"])
        first_book.save(initial)
        first_book.close()
        latest = book(folder / "补录.xlsx", native_columns, [
            ["00000001", "2026-12-06 08:00:00", "模拟一路", "", "", "入室盗窃", "有人进入住宅行窃并盗走现金。",
             "经核实确有入室盗窃。"],
        ])
        digests = {p: sha256(p.read_bytes()).hexdigest() for p in (initial, latest)}
        rules = folder / "rules.json"
        save_default_rules(executable, rules)
        options = dict(jurisdiction_path=str(jurisdiction), rules_path=str(rules))
        rows, summary = classify_records(executable, ledger, [initial, latest], lambda *_: None, **options)
        records = {r["接警单编号"]: r for r in rows}
        assert len(rows) == summary["created"] == 6 and summary["duplicate"] == summary["updated"] == 1
        assert records["00000001"]["案类"] == "入室盗窃" and "盗窃" in records["00000001"]["分类标签"]
        assert records["00000002"]["专项标签"] == ["涉手机"] and records["00000002"]["原始列"][-1][1] == "原表字段"
        assert records["00000002"]["报警时间"] == "2026-12-06 09:00:00"
        assert records["00000003"]["待复核"]
        assert records["00000004"]["案类"] == "食药环"
        assert records["00000006"]["案类"] == "双抢" and records["00000006"]["地址状态"] == "建议确认"
        ledger.review([records["00000003"]], "exclude", "")
        ledger.assign("未知测试地点", "甲区", "测试甲", rows)
        assert records["00000003"]["案类"] == "其他" and not records["00000003"]["待复核"]
        assert ledger.query("2026-12-06", "2026-12-06")[2]["地址状态"] == "已人工确认"
        rows, summary = classify_records(executable, ledger, [initial, latest], lambda *_: None, **options)
        assert summary["created"] == 0 and summary["refreshed"] == 6
        assert next(r for r in rows if r["接警单编号"] == "00000003")["人工处理"] == "人工排除"
        ledger.review([next(r for r in rows if r["接警单编号"] == "00000003")], "rejudge", "涉赌")
        ledger.review([next(r for r in rows if r["接警单编号"] == "00000002")], "rejudge", "扒窃")
        _, statistics, manual = period_stats(ledger, "2026-12-01", "2026-12-06")
        assert statistics[0][2]["总警情"] == 4 and statistics[0][2]["涉赌"] == 1
        assert statistics[0][2]["盗窃"] == 2 and statistics[0][2]["扒窃"] == 1
        assert statistics[0][3]["总警情"] == statistics[0][4]["总警情"] == 1
        _, no_previous, manual_coverage = period_stats(ledger, "2026-12-06", "2026-12-06")
        assert stat_values(no_previous[0], "总警情", manual_coverage)[:4] == [4, None, 1, ""]
        report, stats = folder / "筛选结果.xlsx", folder / "统计.xlsx"
        export_incidents(report, rows, summary)
        export_statistics(stats, statistics, manual)
        alias = folder / "首批引用.xlsx"
        alias.hardlink_to(initial)
        for source in (initial, alias):
            try:
                export_incidents(source, rows, summary)
            except ValueError:
                pass
            else:
                raise AssertionError("Export replaced an input workbook.")
        wb = load_workbook(report)
        try:
            assert len(wb.sheetnames) == 7 and wb["分类明细"].max_row == 7
            assert wb["原表字段"].max_row == 8
            assert wb["分类明细"]["A2"].value == "00000001" and wb["分类明细"]["A2"].data_type == "s"
            assert wb["分类明细"]["B2"].is_date
        finally:
            wb.close()
        ledger.remember("service:2026-12", {"破案数": 3, "调解数": 1})
        pngs, ppt, html = export_dashboard(folder / "大屏", ledger, "模拟单位", "2026-12")
        assert len(Presentation(ppt).slides) == 3
        for png in pngs:
            with Image.open(png) as image:
                assert image.size == (3840, 2160)
        page = html.read_text(encoding="utf-8")
        assert page.count("data:image/png;base64,") == 3 and "00000001" not in page and "未知测试地点" not in page
        assert all(label in page for label in ("近30天走势", "24小时时段", "各警区环比", "纠纷处结率", "近7天警情记录"))
        assert {p: sha256(p.read_bytes()).hexdigest() for p in digests} == digests
        feedback = book(folder / "仅反馈.xlsx", ["接警单编号", "反馈内容"],
                        [["00000002", "经回访已确认报案情况属实。"]])
        updated, _ = classify_records(executable, ledger, [feedback], lambda *_: None, **options)
        assert updated[0]["报警时间"] == "2026-12-06 09:00:00" and updated[0]["事件详情"] == "报警人手机被偷。"
        ledger.review(updated, "confirm", "")
        configured = json.loads(rules.read_text(encoding="utf-8"))
        configured["rules"].append({"category": "人工自定义", "keywords": ["手机被偷"]})
        rules.write_text(json.dumps(configured, ensure_ascii=False), encoding="utf-8")
        custom, _ = classify_records(executable, ledger, [feedback], lambda *_: None, **options)
        assert "人工自定义" in custom[0]["分类标签"] and custom[0]["待复核"]
        root = tk.Tk()
        root.withdraw()
        try:
            app = IncidentApp(root, executable, ledger)
            app.rows, app.summary = rows, summary
            for name in ("files", "results", "stats", "dashboard"):
                app.show(name)
                root.update_idletasks()
            assert {"files", "results", "stats", "dashboard"} == set(app.nav)
        finally:
            root.destroy()
    print("PASS: dual-format workbook mapping, batch update, rules, merged screening, review persistence, jurisdiction memory, period statistics, Excel, dashboard, desktop pages")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--native", type=Path, required=True)
    verify(arg.parse_args().native.resolve())
