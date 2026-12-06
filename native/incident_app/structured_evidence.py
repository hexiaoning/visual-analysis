"""Field, narrative, and disposition signals used inside the fused classifier."""

from functools import lru_cache
import json
from pathlib import Path
import re


STRUCTURED = ("报警子类", "报警细类", "报警类型", "报警类别")
OUTCOME = ("反馈内容", "处理结果")
NARRATIVE = ("事件详情", *OUTCOME, *STRUCTURED[:3])
CONFIRM = ("确有", "确认存在", "确认有", "查实存在", "查实有人", "查明存在", "经复查发现",
           "经核查发现", "经核实发现", "经查证实", "现场查获", "监控确认")
DENIAL = ("未发现", "未见", "未发生", "没有", "并无", "并未", "不存在",
          "查无", "未检出", "未证实", "财物完好", "未遭遇", "否认")
UNCERTAIN = ("尚不能确定", "无法确定", "不能确定", "未能确定", "尚未确定",
             "未明确", "未说明", "没有说明", "尚不清楚", "仍待核实")
CLAUSE = re.compile(r"[，。；：！？,;!?\r\n]")
SENTENCE = re.compile(r"[。；！？;!?\r\n]")


@lru_cache(maxsize=1)
def ruleset():
    return json.loads(Path(__file__).with_name("evidence_rules.json").read_text(encoding="utf-8"))


def longest(text, words):
    return max((word for word in words if word in text), key=lambda word: len(word.encode("utf-8")), default="")


def combination(text, groups):
    for group in groups:
        matches = [longest(text, (choices,) if isinstance(choices, str) else choices) for choices in group]
        if all(matches):
            return "＋".join(matches)
    return ""


def positions(text, word, start=0):
    index = text.find(word, start)
    while index != -1:
        yield index
        index = text.find(word, index + len(word))


def nearby(text, start, span_commas=False):
    pattern = SENTENCE if span_commas else CLAUSE
    return pattern.split(text[start:start + 32], maxsplit=1)[0]


def confirmed(text, start, targets):
    for cue in CONFIRM:
        for index in positions(text, cue, start):
            if text[:index].endswith(("未", "没有", "无法", "不能", "尚未")):
                continue
            clause = nearby(text, index + len(cue))
            if any(word in clause for word in ("并无", "没有", "不存在", "未发现", "是否")):
                continue
            if any(word in clause for word in targets):
                return True
    return False


def explicit_review(text, keywords, targets, clarified):
    word = longest(text, keywords)
    if not word or not targets:
        return word
    can_clarify = word.startswith(("未见", "没有", "并未", "无")) or any(
        term in word for term in ("未发现", "不属实", "误会"))
    if can_clarify and (clarified or confirmed(text, text.rfind(word) + len(word), targets)):
        return ""
    return word


def contextual_review(text, targets, clarified):
    if not text or not targets or clarified:
        return ""
    for group, uncertain in ((UNCERTAIN, True), (DENIAL, False)):
        for cue in group:
            for index in positions(text, cue):
                clause = nearby(text, index, uncertain)
                if uncertain and not any(word in clause for word in ("是否", "有无", "有没有")):
                    continue
                if any(word in clause for word in targets) and not confirmed(text, index + len(clause), targets):
                    return clause
    return ""


def field_signals(row):
    def value(name):
        if name == "报警类别":
            return row.get(name) or row.get("警情类别") or ""
        return row.get(name) or ""

    rules = ruleset()
    details = value("事件详情")
    hits = []
    for rule in rules["rules"]:
        category, targets = rule["category"], rule.get("context_targets", ())
        positive, negative = [], []
        priority, weak = len(STRUCTURED), False
        for i, field in enumerate(STRUCTURED):
            if term := longest(value(field), rule.get("structured", ())):
                positive.append(f"{field}「{term}」")
                priority = i
                break
        if term := longest(details, rule.get("keywords", ())):
            positive.append(f"事件详情「{term}」")
        elif term := combination(details, rule.get("all_of", ())):
            positive.append(f"事件详情组合「{term}」")
        elif not positive and (term := combination(details, rule.get("review_all_of", ()))):
            positive.append(f"事件详情待核实组合「{term}」")
            weak = True
        if not positive:
            continue
        outcome_confirmed = bool(targets) and any(confirmed(value(field), 0, targets) for field in OUTCOME)
        for field in NARRATIVE:
            text = value(field)
            clarified = outcome_confirmed and field == "事件详情"
            term = (explicit_review(text, rule.get("exclude", ()), targets, clarified)
                    or explicit_review(text, rules["review_keywords"], targets, clarified)
                    or contextual_review(text, targets, clarified))
            if term:
                negative.append(f"{field}「{term}」")
        for field in OUTCOME:
            text = value(field)
            term = longest(text, rule.get("outcome_exclude", ())) or longest(text, rules["outcome_review_keywords"])
            if term:
                negative.append(f"{field}「{term}」")
        hits.append((priority, category, positive, negative, weak))
    if not hits:
        return {}
    hits.sort(key=lambda hit: hit[0])
    return {
        "categories": [hit[1] for hit in hits],
        "evidence": [f"{category} · {reason}" for _, category, positive, _, _ in hits for reason in positive],
        "conflicts": [f"{category} · {reason}" for _, category, _, negative, _ in hits for reason in negative],
        "status": "待复核" if len(hits) > 1 or any(negative or weak for _, _, _, negative, weak in hits) else "命中",
    }
