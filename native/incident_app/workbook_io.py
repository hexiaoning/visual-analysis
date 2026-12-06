"""Read both dispatch workbook layouts without coercing identifiers to numbers."""

from contextlib import contextmanager
from datetime import date, datetime, time, timedelta
from pathlib import Path
import re

from openpyxl import Workbook, load_workbook
from openpyxl.utils.datetime import from_excel


ALIASES = {
    "接警单编号": ("接警单编号", "报警编号", "警情编号", "事件单编号", "受理单编号", "案件编号", "编号"),
    "报警时间": ("报警时间", "接警时间", "发案时间", "出警时间", "报警日期", "接报时间", "时间"),
    "警情地址": ("接警单警情地址", "警情地址", "事发地址", "案发地址", "报警地址", "发生地点", "地址", "地点"),
    "事件详情": ("事件详情", "警情内容", "报警内容", "简要案情", "警情详情", "报警详情", "案情", "描述"),
    "警情类别": ("接警单警情类别", "警情类别", "案件类型", "类别", "分类"),
    "报警类别": ("报警类别",),
    "报警类型": ("报警类型", "报警方式", "接警方式"),
    "报警子类": ("报警子类", "警情子类", "事件子类"),
    "报警细类": ("报警细类", "警情细类", "事件细类"),
    "反馈内容": ("反馈内容", "反馈", "处警反馈", "接处警反馈"),
    "处理结果": ("处理结果", "处置结果", "出警结果"),
    "联系电话": ("联系电话", "报警电话", "来电号码", "电话"),
}
CASE_FIELDS = ("接警单编号", "报警时间", "警情地址", "事件详情", "警情类别", "报警类别", "报警类型",
               "报警子类", "报警细类", "反馈内容", "处理结果", "联系电话")


def text(value):
    return "" if value is None else str(value).strip()


def normalized(value):
    return re.sub(r"[\s_：:()（）·　]+", "", text(value)).lower()


def iso_time(value):
    if isinstance(value, datetime):
        return value.replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return datetime.combine(value, time()).strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        if 1 <= value <= 200000:
            return iso_time(from_excel(value))
        if int(value) == value and len(str(int(value))) in (8, 14):
            value = str(int(value))
        else:
            return ""
    cleaned = re.sub(r"^(\d{4})[./](\d{1,2})[./](\d{1,2})", r"\1-\2-\3", text(value))
    cleaned = cleaned.replace("年", "-").replace("月", "-").replace("日", " ").strip()
    try:
        return datetime.fromisoformat(cleaned).replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y%m%d%H%M%S", "%Y%m%d"):
        try:
            return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    return ""


def identifier(value, number_format):
    if isinstance(value, (float, int)) and not isinstance(value, bool) and int(value) == value:
        digits = str(int(value))
        format_code = (number_format or "").split(";")[0]
        return digits.zfill(len(format_code)) if re.fullmatch("0+", format_code) else digits
    return text(value)


@contextmanager
def worksheets(path):
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        book = load_workbook(path, read_only=True, data_only=True, keep_links=False)
        try:
            yield ((sheet.title, ((tuple((cell.value, cell.number_format) for cell in row))
                                  for row in sheet.iter_rows())) for sheet in book.worksheets)
        finally:
            book.close()
    elif path.suffix.lower() == ".xls":
        import xlrd
        book = xlrd.open_workbook(str(path), on_demand=True, formatting_info=True)
        def legacy_rows(sheet):
            for index in range(sheet.nrows):
                row = []
                for column, cell in enumerate(sheet.row(index)):
                    value = xlrd.xldate_as_datetime(cell.value, book.datemode) if cell.ctype == xlrd.XL_CELL_DATE else cell.value
                    key = book.xf_list[sheet.cell_xf_index(index, column)].format_key
                    row.append((value, book.format_map[key].format_str))
                yield tuple(row)
        try:
            yield ((name, legacy_rows(book.sheet_by_name(name))) for name in book.sheet_names())
        finally:
            book.release_resources()
    else:
        raise ValueError("请选择 .xlsx 或 .xls 警情工作簿。")


def fields(columns, override=None):
    tokens = {i: normalized(value) for i, value in enumerate(columns) if value is not None}
    mapped = {}
    for name, aliases in ALIASES.items():
        for alias in ((override or {}).get(name), *aliases):
            if alias:
                index = next((i for i, token in tokens.items() if token == normalized(alias)), None)
                if index is not None and index not in mapped.values():
                    mapped[name] = index
                    break
    for name, aliases in ALIASES.items():
        if name in mapped:
            continue
        matches = [(len(normalized(alias)), i) for i, token in tokens.items() if i not in mapped.values()
                   for alias in aliases if normalized(alias) in token]
        if matches:
            mapped[name] = max(matches)[1]
    return mapped


def read_dispatch(path, override=None):
    records = []
    best = None
    with worksheets(path) as sheets:
        for sheet, rows in sheets:
            for index, row in enumerate(rows, 1):
                columns = [item[0] for item in row]
                mapping = fields(columns, override)
                anchors = {"接警单编号", "报警时间", "警情地址"} & mapping.keys()
                relevant = {"事件详情", "警情类别", "报警类别", "报警细类", "报警子类", "反馈内容", "处理结果"} & mapping.keys()
                single_description = ("事件详情" in mapping and
                    normalized(columns[mapping["事件详情"]]) in {normalized(x) for x in ALIASES["事件详情"]})
                exact = sum(normalized(columns[i]) in {normalized(x) for x in (*ALIASES[name], (override or {}).get(name))}
                            for name, i in mapping.items())
                if (anchors and relevant) or single_description:
                    score = (2 * len(anchors) + exact + len(mapping), -index)
                    if best is None or score > best[0]:
                        best = score, sheet, index, columns, mapping
                if index >= 24:
                    break
    if best is None:
        raise ValueError(f"{Path(path).name} 中未找到可识别的警情表头。")
    _, sheet, header_index, columns, mapping = best
    with worksheets(path) as sheets:
        rows = next(rows for name, rows in sheets if name == sheet)
        for index, row in enumerate(rows, 1):
            if index <= header_index or not any(text(item[0]) for item in row):
                continue
            record = {name: text(row[column][0]) if column < len(row) else "" for name, column in mapping.items()}
            if "接警单编号" in mapping and mapping["接警单编号"] < len(row):
                record["接警单编号"] = identifier(*row[mapping["接警单编号"]])
            if "报警时间" in mapping and mapping["报警时间"] < len(row):
                record["报警时间"] = iso_time(row[mapping["报警时间"]][0])
            for field in CASE_FIELDS:
                record.setdefault(field, "")
            if not record["警情类别"]:
                record["警情类别"] = record["报警类别"]
            record["源文件"] = str(Path(path).resolve())
            record["源工作表"] = sheet
            record["源行号"] = index
            record["原始列"] = [(text(name) or f"第{i + 1}列", row[i][0], row[i][1])
                              for i, name in enumerate(columns) if i < len(row)]
            records.append(record)
    return records, f"{Path(path).name} / {sheet}，第 {header_index} 行表头，{len(records)} 条"


def append_safe(sheet, values):
    sheet.append(values)
    for cell in sheet[sheet.max_row]:
        if isinstance(cell.value, str):
            cell.data_type = "s"


def native_fixture(path, records):
    columns = ("报警时间", "报警类别", "报警类型", "报警细类", "报警子类", "事件详情", "反馈内容", "处理结果")
    book = Workbook()
    sheet = book.active
    append_safe(sheet, columns)
    for row in records:
        append_safe(sheet, [(row.get("报警类别") or row.get("警情类别")) if name == "报警类别" else row.get(name)
                            for name in columns])
        # A stable non-classification value keeps blank and administrative rows aligned.
        sheet.cell(sheet.max_row, len(columns) + 1, sheet.max_row)
    book.save(path)
