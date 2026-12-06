"""Create the incident workbooks and offline aggregate dashboard."""

from base64 import b64encode
from collections import Counter
from datetime import date, datetime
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

from incident_service import STAT_FIELDS, category_counts, period_stats
from workbook_io import append_safe


DETAIL_FIELDS = (
    "接警单编号", "报警时间", "警情地址", "事件详情", "警情类别", "报警类型", "报警子类", "报警细类",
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


def save_book(book, path):
    path = Path(path)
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
    fields = list(dict.fromkeys((name, i) for row in rows for i, (name, _, _) in enumerate(row["原始列"])))
    append_safe(raw, ["源文件", "源工作表", "源行号", *[name for name, _ in fields]])
    for row in rows:
        originals = {(name, i): (value, fmt) for i, (name, value, fmt) in enumerate(row["原始列"])}
        append_safe(raw, [row["源文件"], row["源工作表"], row["源行号"],
                          *[originals.get(field, (None, None))[0] for field in fields]])
        for column, field in enumerate(fields, 4):
            fmt = originals.get(field, (None, None))[1]
            if fmt:
                raw.cell(raw.max_row, column).number_format = fmt
    for sheet in book:
        style_table(sheet)
    save_book(book, path)


def stat_key(zone, officer, category, period):
    return "\t".join((zone, officer, category, str(period)))


def rate(current, previous):
    if previous == 0:
        return "持平" if current == 0 else "新增"
    return f"{(current - previous) / previous:+.1%}"


def stat_values(record, category, manual):
    zone, officer, *values = record
    counts = [manual.get(stat_key(zone, officer, category, period), counts[category])
              for period, counts in enumerate(values)]
    return [*counts, rate(counts[0], counts[1]), rate(counts[0], counts[2])]


def export_statistics(path, table, manual):
    book = Workbook()
    book.active.title = "全所汇总表"
    officers = book.create_sheet("各民警表")
    for sheet, records in ((book.active, table[:1]), (officers, table[1:])):
        append_safe(sheet, ["警区／单位", "社区民警", *[f"{label}_{period}" for label in STAT_FIELDS for period in PERIOD_LABELS]])
        for record in records:
            zone, officer = record[:2]
            append_safe(sheet, [zone, officer, *[value for label in STAT_FIELDS for value in stat_values(record, label, manual)]])
            for group, label in enumerate(STAT_FIELDS):
                for period in range(3):
                    if stat_key(zone, officer, label, period) in manual:
                        sheet.cell(sheet.max_row, 3 + group * 5 + period).fill = PatternFill("solid", fgColor="FFF2AF")
        style_table(sheet)
    save_book(book, path)


def font(size, bold=False):
    directory = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "simhei.ttf"):
        path = directory / name
        if path.is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def dashboard_image(station, page, month, banner, charts):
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
    for i, (title, pairs) in enumerate(charts):
        left = 70 + i * (width + 23)
        draw.rounded_rectangle((left, 353, left + width, 988), 12, fill="white", outline=BORDER, width=2)
        draw.text((left + 25, 375), title, fill=INK, font=font(34, True))
        pairs = list(pairs)[:10]
        high = max([1, *[n for _, n in pairs]])
        delta = min(65, 502 // max(len(pairs), 1))
        if not pairs:
            draw.text((left + 25, 458), "本期暂无记录", fill=MUTED, font=font(30))
        for line, (name, n) in enumerate(pairs):
            top = 450 + line * delta
            draw.text((left + 25, top), str(name)[:13], fill=INK, font=font(23))
            track = width - 298
            draw.rounded_rectangle((left + 216, top + 4, left + 216 + track, top + 24), radius=7, fill=CANVAS)
            if n:
                draw.rounded_rectangle((left + 216, top + 4, left + 216 + max(7, int(n * track / high)), top + 24), radius=7, fill=ACCENT)
            draw.text((left + width - 70, top), str(n), fill=INK, font=font(21))
    draw.text((70, 1012), "警情统计  ·  月度汇总", fill=MUTED, font=font(25))
    return image.resize((3840, 2160), Image.Resampling.LANCZOS)


def export_dashboard(folder, ledger, station, month):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    start = date.fromisoformat(month + "-01")
    following = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
    end = date.fromordinal(following.toordinal() - 1)
    _, table, manual = period_stats(ledger, str(start), str(end))
    rows = ledger.query(start, end)
    values = stat_values(table[0], "总警情", manual)
    totals = category_counts(rows)
    zones = Counter(row["警区"] or "未分派" for row in rows)
    per_day = Counter(row["报警时间"][8:10] + "日" for row in rows)
    per_hour = Counter(row["报警时间"][11:13] + "时" for row in rows)
    service = ledger.setting("service:" + month, {})
    pages = (
        ("总览", list(zip(PERIOD_LABELS, values)), [
            ("警情类型", [(name, n) for name, n in totals.items() if name != "总警情" and n]),
            ("多发日期", per_day.most_common(10)), ("多发时段", per_hour.most_common(10))]),
        ("警区对比", [("覆盖警区", len(zones)), ("已分派", sum(bool(row["警区"]) for row in rows)),
                      ("待复核", sum(row["待复核"] for row in rows))],
         [("警区警情量", zones.most_common()), ("巡防关注类型", [(key, totals[key]) for key in ("盗窃", "双抢", "电信诈骗", "涉赌", "涉黄")])]),
        ("为民服务", [(field, f"{service[field]:g}" if field in service else "待填报") for field in LEDGER_FIELDS[:4]],
         [("服务台账", [(field, service.get(field, 0)) for field in LEDGER_FIELDS[4:] if field in service]),
          ("警情回顾", [("纠纷调解", sum("调解" in row["处理结果"] for row in rows)),
                          ("已人工确认地址", sum(row["地址状态"] == "已人工确认" for row in rows))])]),
    )
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333333), Inches(7.5)
    images = []
    sections = []
    for index, (name, banner, charts) in enumerate(pages, 1):
        target = root / f"大屏_第{index}页_{name}.png"
        dashboard_image(station, name, month, banner, charts).save(target)
        images.append(target)
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.shapes.add_picture(str(target), 0, 0, deck.slide_width, deck.slide_height)
        src = "data:image/png;base64," + b64encode(target.read_bytes()).decode("ascii")
        detail = "".join(
            f'<h2>{escape(title)}</h2><dl>' + "".join(
                f'<dt>{escape(str(label))}</dt><dd>{value:g}</dd>' for label, value in pairs
            ) + '</dl>' for title, pairs in charts)
        sections.append(f'<section><img src="{src}" alt="{escape(name)}">'
                        f'<details><summary>查看图表数据</summary>{detail}</details></section>')
    ppt = root / "平安大屏_三页.pptx"
    deck.save(ppt)
    html = root / "平安大屏_轮播.html"
    html.write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>警情月度大屏</title>
<style>body{margin:0;background:#102c57;color:white;font:18px system-ui;text-align:center}section{display:none}
section.current{display:block}img{width:100%;height:calc(100vh - 58px);object-fit:contain}
nav{height:50px}button,summary{padding:7px 16px;margin:4px;color:#fff;background:#1f59bf;border:1px solid #c9d3df;border-radius:5px;cursor:pointer}
details{position:fixed;right:18px;top:16px;max-height:84vh;overflow:auto;background:#102c57;text-align:left;border-radius:7px}
details h2{font-size:18px;margin:12px 18px}dl{margin:8px 18px;display:grid;grid-template-columns:1fr 4em;gap:4px 16px}dd{margin:0;text-align:right}</style>
<main>""" + "".join(sections) + """</main><nav><button id="previous">上一页</button><button id="pause">暂停</button>
<button id="next">下一页</button><button id="fullscreen">全屏</button></nav>
<script>const slides=[...document.querySelectorAll('section')];let i=0,paused=false;
function show(){slides.forEach((s,j)=>s.classList.toggle('current',i===j))}
function step(n){i=(i+n+slides.length)%slides.length;show()}
previous.onclick=()=>step(-1);next.onclick=()=>step(1);pause.onclick=()=>{paused=!paused;pause.textContent=paused?'播放':'暂停'};
fullscreen.onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
document.onkeydown=e=>{if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1)};
setInterval(()=>{if(!paused&&!slides[i].querySelector('details').open)step(1)},8500);show();</script></html>""", encoding="utf-8")
    return images, ppt, html
