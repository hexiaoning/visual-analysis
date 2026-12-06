"""Local classification signals and the primary category used by statistics."""

import re


THEFT = "盗窃"
FRAUD = "电信诈骗"
PHONE = "涉手机"
BATTERY = "电动车电瓶"
CAR = "盗窃车内财物"
ROBBERY = "双抢"
VICE = "涉黄"
GAMBLING = "涉赌"
HOME = "入室盗窃"
POCKET = "扒窃"
FOOD = "食药环"
OTHER = "其他"
CATEGORIES = (THEFT, FRAUD, PHONE, BATTERY, CAR, ROBBERY, VICE, GAMBLING, HOME, POCKET, FOOD)
SPECIALTIES = {PHONE, BATTERY, CAR}
THEFT_DETAILS = {HOME, CAR, POCKET}
PRIMARY_ORDER = (FRAUD, ROBBERY, VICE, GAMBLING, FOOD, HOME, CAR, POCKET, THEFT)
NUMBERED = dict(zip(CATEGORIES[:8], ("①盗窃", "②电诈", "③涉手机", "④电动车电瓶",
                                      "⑤车内财物", "⑥双抢", "⑦涉黄", "⑧涉赌")))
STRONG = {
    THEFT: "盗窃|被盗|失窃|被偷|偷走|盗走|行窃|偷拿",
    FRAUD: "电信诈骗|电信网络诈骗|网络诈骗|刷单返利|刷单诈骗|杀猪盘|冒充公检法|虚假投资理财|电诈",
    PHONE: "手机被[盗偷抢扒]|[偷抢]手机|扒窃手机|手机被(?:拿走|顺走)|手机一部被盗",
    BATTERY: "(?:电动车|电瓶车|电动自行车|电动三轮车|电瓶|锂电池|电驴)(?:被盗|被偷|被拆走)|偷(?:电动车|电瓶)",
    CAR: "车内(?:财物|物品|现金|烟酒|钱包|包)?被盗|拉车门|砸车窗|车窗被砸|撬车门|车门被撬|后备箱被撬|车里东西被偷",
    ROBBERY: "抢劫|抢夺|被抢|抢走|两抢|抢包|抢手机|抢项链|抢金饰|强行夺走|拽包",
    VICE: "卖淫|嫖娼|招嫖|淫秽|有偿陪侍|性服务|色情服务|色情交易|涉黄",
    GAMBLING: "聚众赌博|开设赌场|赌博|赌资|赌具|赌场|赌钱|赌局|下注|涉赌|网赌|百家乐|六合彩",
}
WEAK = {
    THEFT: "不见了|丢了|丢失|遗失|不翼而飞|不见",
    PHONE: "手机.{0,3}(?:不见|丢失|丢了)",
    BATTERY: "(?:电动车|电瓶车|电瓶).{0,3}(?:不见|没了|丢了)",
    CAR: "车里东西没了|车门没锁东西被拿",
    GAMBLING: "打麻将|扑克牌|打牌|棋牌",
}
EXCLUDED = {
    THEFT: "自行遗失|自己掉|遗忘|遗落|落在|拾到|拾得|捡到|归还|忘在|没有被盗",
    PHONE: "转账|支付|验证码|手机银行|维修|手机卡|号码|没电|掉水里|意外遗失|滑落|捡到|拾得",
    BATTERY: "汽车电瓶|电瓶没电|亏电|事故|碰撞|上牌|搭电|拖车",
    CAR: "整车被盗|交通事故|砸窗救人|被划|被扎|车内困人",
    GAMBLING: "无赌资|无赌博|正常娱乐|棋牌娱乐|文化活动",
}


def signal_words(pattern, text):
    return list(dict.fromkeys(match.group() for match in re.finditer(pattern, text, re.IGNORECASE)))


def screening_signals(row):
    """Produce primary and specialist signals from the description and original classification fields."""
    text = " ".join(str(row.get(field) or "") for field in ("事件详情", "警情类别", "报警类型"))
    words = {}
    weak = set()
    for name, pattern in STRONG.items():
        hits = signal_words(pattern, text)
        if not hits and name in (PHONE, BATTERY):
            anchor = "手机" if name == PHONE else "电动车|电瓶车|电动自行车|电动三轮车|电驴"
            action = "偷|盗|窃|扒|抢走|顺走|拿走|摸走" if name == PHONE else "偷|盗|窃|拆走|骑走|推走"
            hits = signal_words(f"(?:{anchor})[^。！？；]{{0,8}}(?:{action})|(?:{action})[^。！？；]{{0,8}}(?:{anchor})", text)
            if hits and signal_words(EXCLUDED[name], text):
                hits = []
        if name == FRAUD and not hits:
            hints = signal_words("被骗|诈骗|冒充|骗取|上当", text)
            channels = signal_words("电话|网络|短信|微信|网购|转账|客服|app|验证码|远程|扫码", text)
            hits = [*hints, *channels] if hints and channels else hints
            if hits and not channels:
                weak.add(name)
        if name == CAR and hits and all(re.search("车窗", hit) for hit in hits):
            if not signal_words("现金|财物|物品|钱包|手机|背包|首饰|电脑|香烟", text):
                weak.add(name)
        if not hits and name in WEAK and not signal_words(EXCLUDED.get(name, r"(?!)"), text):
            hits = signal_words(WEAK[name], text)
            if hits:
                weak.add(name)
        if hits:
            words[name] = hits
    if THEFT not in words and not signal_words(EXCLUDED[THEFT], text):
        theft_tags = [name for name in SPECIALTIES if name in words]
        if theft_tags:
            words[THEFT] = []
            if all(name in weak for name in theft_tags):
                weak.add(THEFT)
    primary = next((name for name in PRIMARY_ORDER if name in words), OTHER)
    tags = [name for name in CATEGORIES if name in SPECIALTIES and name in words]
    review = [name for name in [primary, *tags] if name in weak]
    return {
        "案类": NUMBERED.get(primary, primary), "标签": [NUMBERED[name] for name in tags],
        "命中词": {NUMBERED[name]: hits for name, hits in words.items()},
        "待复核": bool(review), "复核原因": "从宽或证据不足：" + "、".join(review) if review else "",
    }


def choose_primary(categories):
    preferred = next((category for category in PRIMARY_ORDER if category in categories), None)
    return preferred or next((category for category in categories if category not in CATEGORIES), OTHER)
