"""Combine native, structured and narrative evidence while preserving review reasons."""

import re

from incident_rules import screening_signals
from structured_evidence import field_signals

THEFT_DETAIL = ("入室盗窃", "盗窃车内财物", "扒窃")
SPECIAL_TAGS = ("涉手机", "电动车电瓶")
ORDER = ("电信诈骗", "双抢", "涉黄", "涉赌", "食药环", *THEFT_DETAIL, "盗窃", *SPECIAL_TAGS)
PYTHON_LABELS = {
    "①盗窃": "盗窃", "②电诈": "电信诈骗", "③涉手机": "涉手机", "④电动车电瓶": "电动车电瓶",
    "⑤车内财物": "盗窃车内财物", "⑥双抢": "双抢", "⑦涉黄": "涉黄", "⑧涉赌": "涉赌",
}
STRUCTURED_FIELDS = ("报警子类", "报警细类", "报警类别", "警情类别", "报警类型")
OUTCOME_FIELDS = ("反馈内容", "反馈", "处理结果")
CLAUSE = re.compile(r"[。！？；;!?\n]+")
CHECKED = re.compile(r"经(?:核实|核查|调查|查证|复核|查明)|查(?:实|明)|核(?:实|查)(?:后|确认)|核对后|(?:民警|警方)(?:核实|核查|查明)|监控显示|经鉴定")
UNTRUE = re.compile(r"(?:报警(?:内容|人所述)?|举报(?:内容|事项)?|警情)(?:并)?(?:不实|不属实|系误报|系误会)|(?:系|为|认定|承认|确认|证实|属(?:于)?|构成)(?:虚假举报|谎报警情|虚报警情|报假警|误报|误会)|(?:报警人|举报人)承认(?:编造|捏造)|(?:核实|查明|查证|调查)(?:后)?[，,]?(?:并)?不属实")
LOSS_ONLY = re.compile(r"(?:系|为|确认|证实|属于|只是|实为)(?:其|本人|自行|自己)?(?:遗失|遗落|遗忘|丢失|不慎掉落|落在)|(?:遗失|遗落|落在).{0,14}(?:找到|交还|归还|送还|交回)")
DENIAL = re.compile(r"查无|未(?:发现|见|发生|证实|查实|检出|有|遭遇)|并(?:未|无|非)|没有|不(?:存在|是|属实)|排除|无法(?:确定|确认)|不能确定")
LIMITED = re.compile(r"仅(?:来电|电话)?咨询|只是咨询|重复(?:报警|警情|来电)|反诈(?:宣传|演练|咨询|提醒|预警)|假设|演习")
RESTORED = re.compile(r"(?:确认|证实|查实|现场查获|查明|实际|确有|属实)")
UNRESOLVED = re.compile(r"(?:尚未|尚不能|无法|不能|难以|有待|仍需|尚需|待进一步).{0,11}$")
TRANSFER = re.compile(r"被(?:盗|偷|扒|抢(?!救|购))|失窃|窃取|窃得|偷(?:走|取|窃)|盗(?:走|取|窃)|扒(?:走|窃)|抢(?:走|劫|夺)|夺走|顺走|拿走|拎走|摸走|拆走")
THEFT_ACTION = re.compile(r"(?:窃取|窃得|偷走|盗走|扒走|趁[^。；]{0,22}(?:拿走|取走|顺走|摸走)|偷偷(?:拿走|取走|拎走)|顺手(?:带走|拿走|拎走)|盗取|偷取)")
PROPERTY = re.compile(r"手机|电瓶|电动车|现金|钱包|贵重物品|财物|电脑|首饰|衣物|货物|包裹|物品|汽车|摩托车|自行车|香烟|粮食|金银|手提包|挎包|背包|箱包|钥匙|电缆|电线|柴油|物资|人民币|[一二两三四五六七八九十\d]+元")
PHONE = re.compile(r"手机|移动电话|智能手机")
BATTERY = re.compile(r"电(?:动(?:自行|三轮)?车|瓶车|单车|摩托车|驴)|助力车")
DIGITAL = re.compile(r"(?:账号|账户|游戏|验证码|话费|资金|平台)(?:被盗|失窃|盗取)|(?:盗取|盗窃)(?:账号|账户|游戏|话费|资金)")
TAG_TARGETS = {
    "盗窃": ("盗窃", "偷窃", "被盗", "失窃", "被偷", "遗失", "遗落", "落在"),
    "入室盗窃": ("入室", "入户", "盗窃", "被盗", "被偷", "失窃"),
    "盗窃车内财物": ("车内", "车里", "财物", "盗窃", "被盗"),
    "扒窃": ("扒窃", "扒盗", "偷走", "被盗", "被偷"),
    "涉手机": ("手机被盗", "手机被偷", "手机被抢", "偷手机", "抢手机", "手机失窃"),
    "电动车电瓶": ("电动车", "电瓶", "电池", "电驴"),
    "双抢": ("抢劫", "抢夺", "被抢", "持刀", "抢走"),
    "电信诈骗": ("诈骗", "被骗", "电诈", "刷单", "骗取", "受骗"),
    "涉黄": ("涉黄", "卖淫", "嫖娼", "色情", "淫秽", "有偿陪侍"),
    "涉赌": ("涉赌", "赌博", "赌资", "赌局", "赌钱", "赌场"),
    "食药环": ("食药环", "食品安全", "假药", "污染", "排污", "排放", "危险废物"),
}
EXPLICIT = {
    "盗窃": ("盗窃", "被盗", "失窃", "被偷"),
    "电信诈骗": ("电信诈骗", "电信网络诈骗", "网络诈骗", "电诈", "刷单返利", "冒充公检法"),
    "入室盗窃": ("入室盗窃", "入户盗窃"), "盗窃车内财物": ("车内财物被盗", "车内物品被盗", "盗窃车内财物"),
    "扒窃": ("扒窃", "扒盗"), "双抢": ("抢劫", "抢夺"), "涉黄": ("卖淫", "嫖娼", "淫秽物品"),
    "涉赌": ("赌博", "开设赌场", "聚众赌博"), "食药环": ("污染环境", "非法排污", "销售假药", "有毒有害食品"),
}


def _strings(values):
    if isinstance(values, str):
        return [values] if values else []
    return [str(value) for value in values or () if value]


def _text(value):
    return "" if value is None else str(value).strip()


def _contains(text, words):
    return any(word in text for word in words)


def _word_map(data):
    words = data.get("命中词", {})
    if isinstance(words, dict):
        return {PYTHON_LABELS.get(label, label): _strings(evidence) for label, evidence in words.items()}
    return {}


def _local_candidates(details, offers):
    """Infer physical property tags inside a clause with an appropriation verb."""
    for clause in CLAUSE.split(details):
        if not clause or DENIAL.search(clause) or DIGITAL.search(clause):
            continue
        transfer = TRANSFER.search(clause)
        if not transfer:
            continue
        if THEFT_ACTION.search(clause) and PROPERTY.search(clause):
            offers("盗窃", "事件详情", clause, 2)
        for category, anchor in (("涉手机", PHONE), ("电动车电瓶", BATTERY)):
            name = anchor.search(clause)
            if name and abs(name.start() - transfer.start()) <= 20:
                offers(category, "事件详情", clause, 2)


def _last_conclusions(original, outcome, category):
    """A definitive closing note can override an earlier allegation in its scope."""
    confirmations = []
    conflicts = []
    definitive = False
    for source, text in [*original, *outcome]:
        for clause in CLAUSE.split(text):
            if not clause:
                continue
            official = source in OUTCOME_FIELDS or CHECKED.search(clause) is not None
            related = _contains(clause, TAG_TARGETS[category])
            no_event = UNTRUE.search(clause)
            lost = LOSS_ONLY.search(clause) if category in ("盗窃", *THEFT_DETAIL, *SPECIAL_TAGS) else None
            if lost and category == "涉手机" and not PHONE.search(clause):
                lost = None
            if lost and category == "电动车电瓶" and not (BATTERY.search(clause) or "电瓶" in clause):
                lost = None
            denial = DENIAL.search(clause) if related else None
            administrative = LIMITED.search(clause)
            positive = RESTORED.search(clause) if official and related else None
            exclusion = no_event or lost
            if exclusion and official and not UNRESOLVED.search(clause[:exclusion.start()]):
                definitive = True
                conflicts.append(f"{category} · {source}「{clause[:160]}」")
            elif exclusion or denial or administrative:
                conflicts.append(f"{category} · {source}「{clause[:160]}」")
            elif positive:
                definitive = False
                confirmations.append(f"{category} · {source}「{clause[:160]}」")
    return definitive, confirmations, conflicts


def classify(row):
    return _fuse(row, field_signals(row), screening_signals(row))


def _fuse(row, native, python):
    grades = {}
    evidence = _strings(native.get("evidence"))
    conflicts = _strings(native.get("conflicts"))
    native_categories = _strings(native.get("categories"))
    accepted_native = [category for category in native_categories if category in ORDER]

    def offer(category, field, text, grade):
        if category not in ORDER:
            return
        grades[category] = max(grades.get(category, 0), grade)
        if text:
            evidence.append(f"{category} · {field}「{text[:160]}」")

    for category in accepted_native:
        grade = 3 if any(item.startswith(category + " · 报警") for item in evidence) else 2
        if any(item.startswith(category + " · 事件详情待核实") for item in evidence):
            grade = 1
        offer(category, "原生规则", "", grade)

    original = [("事件详情", next((_text(row.get(name)) for name in ("事件详情", "警情内容", "报警内容")
                              if _text(row.get(name))), ""))]
    details = original[0][1]
    outcome = [(field, _text(row.get(field))) for field in OUTCOME_FIELDS if _text(row.get(field))]
    python_words = _word_map(python)
    python_primary = PYTHON_LABELS.get(python.get("案类"), python.get("案类"))
    python_tags = tuple(PYTHON_LABELS.get(name, name) for name in _strings(python.get("标签")))
    python_why = _text(python.get("复核原因"))
    for category in dict.fromkeys((python_primary, *python_tags)):
        terms = python_words.get(category, [])
        is_tentative = python.get("待复核") and (
            not python_why
            or any(name in python_why for name, normalized in PYTHON_LABELS.items() if normalized == category)
            or (category == python_primary and not python_tags)
            or any(term in python_why for term in terms)
        )
        offer(category, "小林命中词", "、".join(terms), 1 if is_tentative else 2)

    for field in STRUCTURED_FIELDS:
        hint = _text(row.get(field))
        for category, terms in EXPLICIT.items():
            if hint in terms or hint == category:
                offer(category, field, hint, 3)

    _local_candidates(details, offer)

    # 小林中被主案类压住的另一类，需要独立的明确命中词才继续作为候选。
    for category, terms in python_words.items():
        if category not in grades and category != "盗窃" and set(terms).intersection(EXPLICIT.get(category, ())):
            offer(category, "小林补充线索", "、".join(terms), 1)

    if "双抢" in grades and "盗窃" in grades and not set(THEFT_DETAIL).intersection(grades):
        if not THEFT_ACTION.search(details) and not _contains(details, EXPLICIT["盗窃"]):
            grades.pop("盗窃")

    for category in tuple(grades):
        excluded, confirmed, negative = _last_conclusions(original, outcome, category)
        evidence.extend(confirmed)
        conflicts.extend(negative)
        if excluded:
            grades.pop(category)

    detail_grades = [grades[category] for category in THEFT_DETAIL if category in grades]
    if detail_grades:
        grades["盗窃"] = max(grades.get("盗窃", 0), *detail_grades)

    main_types = set(grades).difference(SPECIAL_TAGS)
    if main_types.intersection(THEFT_DETAIL):
        main_types.discard("盗窃")
    if len(main_types) > 1 and main_types - set(THEFT_DETAIL):
        conflicts.append("存在多个主案类候选，需要结合案情确认")
    if python_why and any(grade == 1 for grade in grades.values()):
        conflicts.append(python_why)

    categories = [category for category in ORDER if category in grades]
    review = bool(conflicts or 1 in grades.values() or (native_categories and native.get("status") == "待复核"))
    return {"categories": categories, "review": review,
            "evidence": list(dict.fromkeys(evidence)), "conflicts": list(dict.fromkeys(conflicts))}
