from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping
from typing import Any

from surveycore.core.psychometrics.ordinal_options import (
    OrdinalOptionMapping,
    infer_ordinal_option_mapping,
)

_LEADING_INDEX_RE = re.compile(
    r"^\s*(?:[\(\[（【]?\s*(?:[A-Za-z]|\d{1,2})\s*[\)\]）】]?[\.、:：\-—=\)\s]+|[①②③④⑤⑥⑦⑧⑨⑩]\s*)"
)
_TRAILING_SCORE_RE = re.compile(r"[\(\[（【]?\s*(-?\d{1,3})\s*(?:分|点|级|星)\s*[\)\]）】]?\s*$")
_LEADING_SCORE_RE = re.compile(
    r"^\s*(-?\d{1,3})\s*(?:分|点|级|星)\s*(?:[\-—:：、\.·=\s]+|[\(\[（【]|$)"
)
_SCORE_ANNOTATION_RE = re.compile(r"[\(\[（【]\s*-?\d{1,3}\s*(?:分|点|级|星)?\s*[\)\]）】]")

_PURE_SIGNED_NUM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:分|点|级|星|%|\uff05)?\s*$"
)
_ANCHOR_LEAD_RE = re.compile(
    r"^\s*([+-]?\d{1,3})\s*(?:(分|点|级|星))?\s*(?:[\-—:：、\.·=\s]+|[\(\[（【](.*?)[\)\]）】])?\s*(.*?)\s*$"
)
_ANCHOR_TRAIL_RE = re.compile(
    r"^\s*(.*?)\s*(?:[\-—:：、\.·=\s]+|[\(\[（【])\s*([+-]?\d{1,3})\s*(?:(分|点|级|星))?\s*[\)\]）】]?\s*$"
)

_EXACT_ORDINAL_GROUPS: tuple[tuple[str, ...], ...] = (
    # 4-point Chinese scales
    ("完全不符合", "不太符合", "比较符合", "完全符合"),
    ("完全不符合", "比较不符合", "比较符合", "完全符合"),
    ("非常不符合", "不符合", "符合", "非常符合"),
    ("非常不符合", "不太符合", "比较符合", "非常符合"),
    ("很不符合", "不太符合", "比较符合", "很符合"),
    ("非常不同意", "不同意", "同意", "非常同意"),
    ("非常不同意", "不太同意", "比较同意", "非常同意"),
    ("完全不同意", "不同意", "同意", "完全同意"),
    ("完全不同意", "比较不同意", "比较同意", "完全同意"),
    ("非常不赞同", "不赞同", "赞同", "非常赞同"),
    ("非常不满意", "不满意", "满意", "非常满意"),
    ("非常不满意", "不太满意", "比较满意", "非常满意"),
    ("非常不重要", "不太重要", "比较重要", "非常重要"),
    ("完全没有", "轻微", "中等", "非常严重"),
    ("从不", "偶尔", "经常", "总是"),
    ("从未", "偶尔", "经常", "总是"),
    ("从不", "很少", "有时", "经常"),
    ("从不", "偶尔", "有时", "经常"),
    # 5-point Chinese scales
    ("完全不符合", "比较不符合", "一般", "比较符合", "完全符合"),
    ("非常不符合", "比较不符合", "一般", "比较符合", "非常符合"),
    ("完全不符合", "不太符合", "一般", "比较符合", "完全符合"),
    ("非常不符合", "不符合", "一般", "符合", "非常符合"),
    ("很不符合", "不符合", "一般", "符合", "很符合"),
    ("非常不同意", "比较不同意", "一般", "比较同意", "非常同意"),
    ("完全不同意", "不同意", "一般", "同意", "完全同意"),
    ("完全不同意", "比较不同意", "一般", "比较同意", "完全同意"),
    ("非常不同意", "比较不同意", "中立", "比较同意", "非常同意"),
    ("完全不同意", "不同意", "中立", "同意", "完全同意"),
    ("非常不赞同", "不赞同", "一般", "赞同", "非常赞同"),
    ("完全不赞同", "不太赞同", "一般", "比较赞同", "完全赞同"),
    ("完全不认同", "不认同", "一般", "认同", "完全认同"),
    ("非常不认同", "不太认同", "一般", "比较认同", "非常认同"),
    ("非常不满意", "不太满意", "一般", "比较满意", "非常满意"),
    ("完全不满意", "不满意", "一般", "满意", "完全满意"),
    ("非常不重要", "不太重要", "一般", "比较重要", "非常重要"),
    ("非常不重要", "不重要", "一般", "重要", "非常重要"),
    ("完全不了解", "不太了解", "一般", "比较了解", "非常了解"),
    ("完全不熟悉", "不太熟悉", "一般", "比较熟悉", "非常熟悉"),
    ("非常困难", "比较困难", "一般", "比较容易", "非常容易"),
    ("非常不可能", "不太可能", "一般", "比较可能", "非常可能"),
    ("完全不信任", "不太信任", "一般", "比较信任", "非常信任"),
    ("完全没有帮助", "帮助不大", "一般", "比较有帮助", "非常有帮助"),
    ("毫无帮助", "帮助不大", "一般", "较有帮助", "非常有帮助"),
    ("完全没用", "不太有用", "一般", "比较有用", "非常有用"),
    ("从不", "很少", "有时", "经常", "总是"),
    ("几乎从不", "很少", "有时", "经常", "总是"),
    ("几乎没有", "偶尔", "有时", "经常", "总是"),
    ("从未", "偶尔", "有时", "经常", "总是"),
    ("完全没有", "偶尔", "有时", "经常", "总是"),
    # 6-point Chinese scales
    ("非常不同意", "比较不同意", "有点不同意", "有点同意", "比较同意", "非常同意"),
    ("非常不同意", "不同意", "有点不同意", "有点同意", "同意", "非常同意"),
    ("非常不同意", "不同意", "比较不同意", "比较同意", "同意", "非常同意"),
    ("完全不同意", "很不同意", "比较不同意", "比较同意", "很同意", "完全同意"),
    ("完全不同意", "比较不同意", "有点不同意", "有点同意", "比较同意", "完全同意"),
    ("完全不符合", "比较不符合", "有点不符合", "有点符合", "比较符合", "完全符合"),
    ("非常不符合", "比较不符合", "有点不符合", "有点符合", "比较符合", "非常符合"),
    ("完全不符合", "很不符合", "不太符合", "比较符合", "很符合", "完全符合"),
    ("非常不符合", "很不符合", "不太符合", "比较符合", "很符合", "非常符合"),
    ("非常不满意", "比较不满意", "有点不满意", "有点满意", "比较满意", "非常满意"),
    ("非常不满意", "不满意", "不太满意", "基本满意", "满意", "非常满意"),
    ("从不", "极少", "偶尔", "有时", "经常", "总是"),
    # 7-point Chinese scales
    ("非常不同意", "不同意", "有点不同意", "一般", "有点同意", "同意", "非常同意"),
    ("非常不同意", "不同意", "有点不同意", "中立", "有点同意", "同意", "非常同意"),
    ("非常不同意", "比较不同意", "有点不同意", "一般", "有点同意", "比较同意", "非常同意"),
    ("非常不同意", "比较不同意", "有点不同意", "中立", "有点同意", "比较同意", "非常同意"),
    ("非常不同意", "不同意", "比较不同意", "一般", "比较同意", "同意", "非常同意"),
    ("非常不同意", "不同意", "比较不同意", "中立", "比较同意", "同意", "非常同意"),
    ("完全不同意", "很不同意", "有点不同意", "一般", "有点同意", "很同意", "完全同意"),
    ("完全不同意", "很不同意", "有点不同意", "中立", "有点同意", "很同意", "完全同意"),
    ("完全不同意", "比较不同意", "有点不同意", "一般", "有点同意", "比较同意", "完全同意"),
    ("完全不同意", "比较不同意", "有点不同意", "中立", "有点同意", "比较同意", "完全同意"),
    ("完全不符合", "比较不符合", "有点不符合", "一般", "有点符合", "比较符合", "完全符合"),
    ("完全不符合", "比较不符合", "有点不符合", "中立", "有点符合", "比较符合", "完全符合"),
    ("完全不符合", "很不符合", "不太符合", "一般", "比较符合", "很符合", "完全符合"),
    ("非常不符合", "不符合", "有点不符合", "一般", "有点符合", "符合", "非常符合"),
    ("非常不符合", "比较不符合", "有点不符合", "一般", "有点符合", "比较符合", "非常符合"),
    ("非常不满意", "不满意", "有点不满意", "一般", "有点满意", "满意", "非常满意"),
    ("非常不满意", "比较不满意", "有点不满意", "一般", "有点满意", "比较满意", "非常满意"),
    ("从不", "极少", "很少", "有时", "经常", "很频繁", "总是"),
    ("从不", "几乎从不", "很少", "有时", "经常", "非常频繁", "总是"),
    # English Likert scales (lowercased, spaces collapsed)
    ("stronglydisagree", "disagree", "agree", "stronglyagree"),
    ("stronglydisagree", "disagree", "neutral", "agree", "stronglyagree"),
    ("stronglydisagree", "disagree", "neitheragreenordisagree", "agree", "stronglyagree"),
    (
        "stronglydisagree",
        "disagree",
        "slightlydisagree",
        "slightlyagree",
        "agree",
        "stronglyagree",
    ),
    (
        "stronglydisagree",
        "disagree",
        "somewhatdisagree",
        "somewhatagree",
        "agree",
        "stronglyagree",
    ),
    (
        "stronglydisagree",
        "disagree",
        "somewhatdisagree",
        "neutral",
        "somewhatagree",
        "agree",
        "stronglyagree",
    ),
    (
        "stronglydisagree",
        "disagree",
        "slightlydisagree",
        "neutral",
        "slightlyagree",
        "agree",
        "stronglyagree",
    ),
    (
        "stronglydisagree",
        "disagree",
        "somewhatdisagree",
        "neitheragreenordisagree",
        "somewhatagree",
        "agree",
        "stronglyagree",
    ),
    ("verydissatisfied", "dissatisfied", "neutral", "satisfied", "verysatisfied"),
    ("never", "rarely", "sometimes", "often", "always"),
    ("never", "seldom", "sometimes", "often", "always"),
    ("notatall", "slightly", "moderately", "very", "extremely"),
)

_NEUTRAL_MARKERS = frozenset(
    {
        "一般",
        "中立",
        "居中",
        "中等",
        "适中",
        "普通",
        "没意见",
        "无意见",
        "不好说",
        "说不清",
        "不确定",
        "不一定",
        "既不赞同也不反对",
        "既不同意也不反对",
        "既不符合也不违背",
        "既不满意也不不满",
        "无所谓",
        "neutral",
        "undecided",
        "neither",
        "neitheragreenordisagree",
        "neitherdisagreenoragree",
    }
)

_SINGLE_CHAR_NEG_SUFFIXES: tuple[str, ...] = ("差", "低", "弱", "慢", "小", "少", "浅", "短", "轻")
_SINGLE_CHAR_POS_SUFFIXES: tuple[str, ...] = ("好", "佳", "高", "强", "快", "大", "多", "深", "长", "重")

_NEGATIVE_STEMS: tuple[str, ...] = (
    "不符合",
    "不同意",
    "不赞同",
    "不认同",
    "不认可",
    "不满意",
    "不支持",
    "不愿意",
    "不赞成",
    "不重要",
    "不了解",
    "不熟悉",
    "不信任",
    "不可能",
    "不喜欢",
    "不愉快",
    "不舒服",
    "不方便",
    "不可靠",
    "不安全",
    "不合理",
    "不公平",
    "不清晰",
    "不准确",
    "不好",
    "不佳",
    "不强",
    "不高",
    "不大",
    "不多",
    "不明显",
    "没帮助",
    "无帮助",
    "帮助不大",
    "没用",
    "无用",
    "无效",
    "无影响",
    "影响很小",
    "影响较小",
    "反对",
    "困难",
    "较难",
    "很难",
    "极难",
    "消极",
    "负面",
    "讨厌",
    "没有",
    "很少",
    "较少",
    "极少",
    "从不",
    "从未",
    # English
    "stronglydisagree",
    "disagree",
    "dissatisfied",
    "unsatisfied",
    "unlikely",
    "unimportant",
    "uncomfortable",
    "unfamiliar",
    "distrust",
    "oppose",
    "unhelpful",
    "useless",
    "ineffective",
    "unwilling",
    "dislike",
    "negative",
    "difficult",
    "poor",
    "bad",
)

_WEAK_NEGATION_PREFIXES: tuple[str, ...] = (
    "不太",
    "不大",
    "不怎么",
    "不很",
    "不够",
    "不甚",
    "不完全",
    "并不",
)

_POSITIVE_STEMS: tuple[str, ...] = (
    "符合",
    "同意",
    "赞同",
    "认同",
    "认可",
    "满意",
    "支持",
    "愿意",
    "赞成",
    "重要",
    "了解",
    "熟悉",
    "信任",
    "可能",
    "喜欢",
    "愉快",
    "舒服",
    "方便",
    "可靠",
    "安全",
    "合理",
    "公平",
    "清晰",
    "准确",
    "有帮助",
    "有用",
    "有效",
    "容易",
    "简单",
    "影响很大",
    "影响较大",
    "明显",
    "积极",
    "正面",
    "经常",
    "总是",
    # English
    "agree",
    "satisfied",
    "likely",
    "important",
    "comfortable",
    "familiar",
    "trust",
    "support",
    "helpful",
    "useful",
    "effective",
    "willing",
    "like",
    "positive",
    "easy",
    "good",
)

# Ordered from strongest to weakest degree modifiers for multi-point bipolar scales (3..9 points)
_DEGREE_TIERS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (60, ("完全", "绝对", "彻底", "极其", "极为", "极度", "毫无", "极力", "completely", "totally", "absolutely", "extremely", "verystrongly")),
    (50, ("非常", "十分", "强烈", "特别", "极", "strongly", "definitely", "very")),
    (40, ("很", "相当", "挺", "颇", "highly", "quite")),
    (20, ("比较", "较为", "较", "偏向", "倾向", "moderately", "fairly", "rather")),
    (15, ("基本", "大致", "差不多", "不太", "不大", "不怎么", "不很", "不够", "不甚", "somewhat", "partially", "mostly")),
    (10, ("有点", "有些", "稍微", "略微", "略", "轻微", "稍", "少许", "一点", "slightly", "alittle", "mildly", "abit")),
)

# Unipolar verbal frequency ladder (3..9 points)
_UNIPOLAR_FREQUENCY_MAP: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("从不", "从未", "从没有", "完全没有", "毫无", "绝不", "没有", "never")),
    (10, ("几乎从不", "几乎没有", "极少", "几乎不", "罕见", "极罕见", "almostnever", "rarely")),
    (20, ("很少", "较少", "极偶尔", "seldom")),
    (30, ("偶尔", "偶有", "occasionally")),
    (40, ("有时", "有时候", "间或", "不时", "一般", "sometimes")),
    (50, ("比较经常", "较常", "较频繁", "常常", "fairlyoften")),
    (60, ("经常", "频繁", "多次", "较多", "很多", "often", "frequently")),
    (70, ("很频繁", "非常频繁", "非常经常", "几乎总是", "绝大多数时候", "veryoften", "almostalways")),
    (80, ("总是", "始终", "一贯", "一直", "每次", "每天都", "全部", "always")),
)

# Unipolar verbal intensity/degree ladder (3..7 points)
_UNIPOLAR_DEGREE_MAP: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("完全没有", "完全不", "一点也不", "一点也没有", "毫无", "根本不", "无", "notatall", "none")),
    (10, ("极轻微", "几乎没有", "极少", "极低", "极弱", "极小", "veryslight", "minimal")),
    (20, ("轻微", "轻度", "有一点", "有点", "略微", "稍有", "较少", "较低", "较弱", "较小", "slightly", "alittle", "mild")),
    (40, ("中等", "中度", "一般", "适中", "居中", "有些", "moderately", "moderate", "somewhat")),
    (55, ("比较明显", "比较强", "比较高", "比较大", "比较多", "比较严重", "较明显", "较强", "较高", "较大", "较多", "较重", "quite", "fairly")),
    (70, ("很明显", "很强", "很高", "很大", "很多", "很严重", "重度", "高度", "非常", "十分", "强烈", "严重", "very", "severe")),
    (85, ("极其", "极为", "极度", "极强", "极高", "极大", "非常严重", "极严重", "完全", "extremely", "completely")),
)

_CN_DIGIT_MAP: dict[str, float] = {
    "零": 0.0,
    "半": 0.5,
    "一": 1.0,
    "两": 2.0,
    "二": 2.0,
    "三": 3.0,
    "四": 4.0,
    "五": 5.0,
    "六": 6.0,
    "七": 7.0,
    "八": 8.0,
    "九": 9.0,
    "十": 10.0,
}

# Unit -> (family, multiplier_to_base)
_QUANT_UNITS: tuple[tuple[str, str, float], ...] = (
    # Time family (base = seconds)
    ("分钟", "time", 60.0),
    ("小时", "time", 3600.0),
    ("钟头", "time", 3600.0),
    ("星期", "time", 604800.0),
    ("个月", "time", 2592000.0),
    ("秒钟", "time", 1.0),
    ("秒", "time", 1.0),
    ("时", "time", 3600.0),
    ("天", "time", 86400.0),
    ("日", "time", 86400.0),
    ("周", "time", 604800.0),
    ("月", "time", 2592000.0),
    ("年", "time", 31536000.0),
    ("岁", "time", 31536000.0),
    # Money family (base = yuan)
    ("万元", "money", 10000.0),
    ("千元", "money", 1000.0),
    ("百元", "money", 100.0),
    ("元", "money", 1.0),
    ("块", "money", 1.0),
    ("万", "money", 10000.0),
    # Percent family
    ("%", "percent", 1.0),
    ("\uff05", "percent", 1.0),
    # Distance/data/weight
    ("公里", "length", 1000.0),
    ("千米", "length", 1000.0),
    ("km", "length", 1000.0),
    ("米", "length", 1.0),
    ("公斤", "weight", 1000.0),
    ("千克", "weight", 1000.0),
    ("kg", "weight", 1000.0),
    ("克", "weight", 1.0),
    ("tb", "data", 1024.0 * 1024.0),
    ("gb", "data", 1024.0),
    ("mb", "data", 1.0),
    # Count family
    ("次", "count", 1.0),
    ("回", "count", 1.0),
    ("个", "count", 1.0),
    ("项", "count", 1.0),
    ("条", "count", 1.0),
    ("篇", "count", 1.0),
    ("本", "count", 1.0),
    ("门", "count", 1.0),
    ("道", "count", 1.0),
    ("题", "count", 1.0),
    ("款", "count", 1.0),
    ("种", "count", 1.0),
    ("件", "count", 1.0),
    ("份", "count", 1.0),
    ("人", "count", 1.0),
    ("家", "count", 1.0),
    ("台", "count", 1.0),
    ("套", "count", 1.0),
)

_UNIT_PATTERN = "|".join(re.escape(u) for u, _, _ in _QUANT_UNITS)
_UNIT_LOOKUP: dict[str, tuple[str, float]] = {u: (fam, mult) for u, fam, mult in _QUANT_UNITS}

_QUANT_RANGE_RE = re.compile(
    rf"^\s*(\d+(?:\.\d+)?|半)\s*({_UNIT_PATTERN})?\s*[-~\uff5e—至到]\s*(\d+(?:\.\d+)?|半)\s*({_UNIT_PATTERN})?\s*(?:之间|左右|上下)?\s*$",
    re.IGNORECASE,
)
_QUANT_SINGLE_RE = re.compile(
    rf"^\s*(?:(少于|不足|不到|低于|小于|不超过|最多|至多|超过|多于|大于|高于|不少于|至少|不低于|<|<=|≤|>|>=|≥)\s*)?"
    rf"(\d+(?:\.\d+)?|半)\s*({_UNIT_PATTERN})?\s*"
    rf"(?:(以内|以下|及以下|不到|左右|上下|以上|及以上|多|以上或更多))?\s*$",
    re.IGNORECASE,
)
_ZERO_QUANT_TEXTS = frozenset({"0", "无", "没有", "从不", "从未", "完全没有", "几乎没有", "none", "never"})
_LOWER_QUALIFIERS = frozenset({"少于", "不足", "不到", "低于", "小于", "不超过", "最多", "至多", "<", "<=", "≤", "以内", "以下", "及以下"})
_UPPER_QUALIFIERS = frozenset({"超过", "多于", "大于", "高于", "不少于", "至少", "不低于", ">", ">=", "≥", "以上", "及以上", "多", "以上或更多"})

_PERIOD_MULTIPLIERS: tuple[tuple[str, float], ...] = (
    ("每小时", 365.0 * 8.0),
    ("一小时", 365.0 * 8.0),
    ("每天", 365.0),
    ("每日", 365.0),
    ("一天", 365.0),
    ("几乎每天", 300.0),
    ("每周", 52.0),
    ("每星期", 52.0),
    ("一周", 52.0),
    ("一星期", 52.0),
    ("每月", 12.0),
    ("每个月", 12.0),
    ("一个月", 12.0),
    ("每季", 4.0),
    ("每季度", 4.0),
    ("每年", 1.0),
    ("一年", 1.0),
)


def _collapse(text: object) -> str:
    return "".join(str(text or "").split()).lower()


def _strip_option_decorations(text: str) -> str:
    cleaned = str(text or "").strip()
    cleaned = _LEADING_SCORE_RE.sub("", cleaned)
    cleaned = _LEADING_INDEX_RE.sub("", cleaned)
    cleaned = _TRAILING_SCORE_RE.sub("", cleaned)
    cleaned = _SCORE_ANNOTATION_RE.sub("", cleaned)
    cleaned = cleaned.strip(" \t\r\n-—:：、.·=()（）[]【】")
    return cleaned


def _rank_monotonic(values: list[float]) -> list[int] | None:
    if len(values) < 2:
        return None
    is_asc = all(a < b - 1e-9 for a, b in itertools.pairwise(values))
    is_desc = all(a > b + 1e-9 for a, b in itertools.pairwise(values))
    if not (is_asc or is_desc):
        return None
    return list(range(len(values))) if is_asc else list(reversed(range(len(values))))


def _parse_numeric_progression(raw_texts: list[str]) -> list[int] | None:
    """Recognize any signed/unsigned arithmetic numeric progression (e.g. 1..7, 0..10, -3..+3, 0..100)."""
    if len(raw_texts) < 3:
        return None
    vals: list[float] = []
    for text in raw_texts:
        match = _PURE_SIGNED_NUM_RE.match(text)
        if not match:
            return None
        vals.append(float(match.group(1)))
    diffs = [b - a for a, b in itertools.pairwise(vals)]
    step = diffs[0]
    if abs(step) < 1e-9:
        return None
    if not all(abs(d - step) <= 1e-6 * max(1.0, abs(step)) for d in diffs):
        return None
    return _rank_monotonic(vals)


def _parse_embedded_score_tags(raw_texts: list[str]) -> list[int] | None:
    if len(raw_texts) < 3:
        return None
    scores: list[float] = []
    for text in raw_texts:
        match = _TRAILING_SCORE_RE.search(text) or _LEADING_SCORE_RE.match(text)
        if not match:
            return None
        scores.append(float(int(match.group(1))))
    diffs = [b - a for a, b in itertools.pairwise(scores)]
    if not diffs or abs(diffs[0]) < 1e-9:
        return None
    if not all(abs(d - diffs[0]) < 1e-6 for d in diffs):
        return None
    return _rank_monotonic(scores)


def _parse_anchored_numeric_scale(raw_texts: list[str]) -> list[int] | None:
    """Recognize endpoint/midpoint-anchored numeric Likert scales (4/5/6/7/9/10/11-point).

    Examples:
      ['1 非常不同意', '2', '3', '4 非常同意']
      ['1 完全不符合', '2', '3', '4 一般', '5', '6', '7 完全符合']
      ['0 非常不可能', '1', ..., '10 非常可能']
      ['-3 非常不同意', '-2', '-1', '0 中立', '+1', '+2', '+3 非常同意']
    Rejects numbered nominal options like ['1. 大一', '2. 大二', '3. 大三', '4. 大四'].
    """
    if len(raw_texts) < 3:
        return None

    nums: list[int] = []
    bare_count = 0
    explicit_unit_count = 0
    anchor_texts: list[str] = []

    for text in raw_texts:
        s = text.strip()
        pure = _PURE_SIGNED_NUM_RE.match(s)
        if pure:
            val_f = float(pure.group(1))
            if not val_f.is_integer():
                return None
            nums.append(int(val_f))
            bare_count += 1
            anchor_texts.append("")
            continue

        lead = _ANCHOR_LEAD_RE.match(s)
        if lead:
            val = int(lead.group(1))
            unit = lead.group(2) or ""
            label = (lead.group(3) or lead.group(4) or "").strip()
            nums.append(val)
            if unit:
                explicit_unit_count += 1
            if not label:
                bare_count += 1
            anchor_texts.append(label)
            continue

        trail = _ANCHOR_TRAIL_RE.match(s)
        if trail:
            label = (trail.group(1) or "").strip()
            val = int(trail.group(2))
            unit = trail.group(3) or ""
            nums.append(val)
            if unit:
                explicit_unit_count += 1
            if not label:
                bare_count += 1
            anchor_texts.append(label)
            continue

        return None

    diffs = [b - a for a, b in itertools.pairwise(nums)]
    if not diffs or abs(diffs[0]) not in {1, 2, 5, 10, 20, 25}:
        return None
    if not all(d == diffs[0] for d in diffs):
        return None

    # Distinguish true numeric scales from numbered categorical options ('1. 大一', '2. 大二', ...):
    # Require either at least one bare numeric middle point, or explicit score units on every option,
    # or negative-to-positive / zero-based scale with >= 4 options.
    has_zero_or_neg = min(nums) <= 0 and len(nums) >= 4
    if bare_count >= 1 or explicit_unit_count == len(raw_texts) or has_zero_or_neg:
        return _rank_monotonic([float(v) for v in nums])

    # If every option has a label and starts at 1, allow ONLY if the endpoints are opposite attitude poles
    first_score = _score_generic_attitude(_collapse(anchor_texts[0]))
    last_score = _score_generic_attitude(_collapse(anchor_texts[-1]))
    if (
        first_score is not None
        and last_score is not None
        and first_score * last_score < 0
    ):
        return _rank_monotonic([float(v) for v in nums])

    return None


def _match_exact_groups(texts: list[str]) -> list[int] | None:
    if len(texts) < 3:
        return None
    for group in _EXACT_ORDINAL_GROUPS:
        if len(group) != len(texts):
            continue
        if tuple(texts) == group:
            return list(range(len(texts)))
        if tuple(texts) == tuple(reversed(group)):
            return list(reversed(range(len(texts))))
    return None


def _score_generic_attitude(text: str) -> int | None:
    if not text:
        return None
    if text in _NEUTRAL_MARKERS:
        return 0

    has_weak_neg = any(prefix in text for prefix in _WEAK_NEGATION_PREFIXES)
    is_negative = any(stem in text for stem in _NEGATIVE_STEMS) or (
        len(text) <= 5 and text.endswith(_SINGLE_CHAR_NEG_SUFFIXES)
    )
    has_pos_stem = any(stem in text for stem in _POSITIVE_STEMS) or (
        len(text) <= 5 and text.endswith(_SINGLE_CHAR_POS_SUFFIXES)
    )
    if has_weak_neg and has_pos_stem:
        is_negative = True
    is_positive = (not is_negative) and has_pos_stem
    if not is_negative and not is_positive:
        return None

    # Determine fine-grained degree magnitude (10..60); bare stem defaults to 30
    magnitude: int | None = None
    for tier_score, markers in _DEGREE_TIERS:
        if any(marker in text for marker in markers):
            magnitude = tier_score
            break
    if magnitude is None:
        magnitude = 30

    return -magnitude if is_negative else magnitude


def _match_generic_attitude_scale(texts: list[str]) -> list[int] | None:
    if not (3 <= len(texts) <= 9):
        return None
    raw_scores: list[int] = []
    for text in texts:
        score = _score_generic_attitude(text)
        if score is None:
            return None
        raw_scores.append(score)

    if len(set(raw_scores)) != len(raw_scores):
        return None
    has_negative = any(score < 0 for score in raw_scores)
    has_positive = any(score > 0 for score in raw_scores)
    if not (has_negative and has_positive):
        return None

    return _rank_monotonic([float(s) for s in raw_scores])


def _match_unipolar_ladder(
    texts: list[str], ladder: tuple[tuple[int, tuple[str, ...]], ...]
) -> list[int] | None:
    if not (3 <= len(texts) <= 9):
        return None
    # Build exact and prefix/substring lookup sorted longest-first to avoid partial clashes
    exact_map: dict[str, int] = {}
    for score, terms in ladder:
        for term in terms:
            exact_map[term] = score

    raw_scores: list[int] = []
    for text in texts:
        if text in exact_map:
            raw_scores.append(exact_map[text])
            continue
        # Allow short compound phrases that contain an unambiguous exact ladder term
        matched: int | None = None
        best_len = 0
        for term, score in exact_map.items():
            if len(term) >= 2 and term in text and len(term) > best_len and len(text) <= len(term) + 4:
                matched = score
                best_len = len(term)
        if matched is None:
            return None
        raw_scores.append(matched)

    if len(set(raw_scores)) != len(raw_scores):
        return None
    return _rank_monotonic([float(s) for s in raw_scores])


def _parse_periodic_frequency_scale(raw_texts: list[str]) -> list[int] | None:
    """Recognize frequency-per-period scales (e.g. '每月少于1次或从不', '每月1-2次', '每周1-2次', '每天1-2次', '每天多次')."""
    if not (3 <= len(raw_texts) <= 10):
        return None

    annual_rates: list[float] = []
    period_hits = 0
    for text in raw_texts:
        s = _collapse(text)
        if not s:
            return None
        if s in {"从不", "从未", "没有", "完全没有", "几乎从不", "never"}:
            annual_rates.append(0.0 if s != "几乎从不" else 0.5)
            continue

        period_mult: float | None = None
        for p_key, mult in _PERIOD_MULTIPLIERS:
            if p_key in s:
                period_mult = mult
                period_hits += 1
                break
        if period_mult is None:
            return None

        # Extract count within the period
        range_m = re.search(r"(\d+(?:\.\d+)?)\s*[-~\uff5e—至到]\s*(\d+(?:\.\d+)?)\s*次?", s)
        single_m = re.search(r"(\d+(?:\.\d+)?)\s*次?", s)
        if range_m:
            count_est = 0.5 * (float(range_m.group(1)) + float(range_m.group(2)))
        elif any(k in s for k in ("多次", "数次", "频繁", "好几次", "几次")):
            count_est = 4.0 if any(k in s for k in ("多次", "频繁", "好几次")) else 2.5
        elif single_m:
            count_est = float(single_m.group(1))
        else:
            count_est = 1.0

        # Adjust for open-ended qualifiers
        if any(k in s for k in ("少于", "不足", "不到", "以下", "以内", "<")):
            count_est *= 0.35 if ("从不" in s or "从未" in s) else 0.55
        elif any(k in s for k in ("以上", "超过", "多于", "大于", "至少", ">")):
            count_est *= 1.45

        annual_rates.append(period_mult * count_est)

    if period_hits < 2:
        return None
    return _rank_monotonic(annual_rates)


def _parse_single_quantitative_option(text: str) -> tuple[str | None, float, bool] | None:
    """Return (unit_family, numeric_midpoint, has_explicit_unit_or_range) for one quantitative option."""
    s = _collapse(text)
    if not s:
        return None
    if s in _ZERO_QUANT_TEXTS:
        return (None, 0.0, False)

    # Check range pattern: e.g. '15-30分钟', '半小时-1小时', '1-2天', '1000-3000元', '0-20%'
    if m := _QUANT_RANGE_RE.match(s):
        v1 = 0.5 if m.group(1) == "半" else float(m.group(1))
        u1 = (m.group(2) or "").lower()
        v2 = 0.5 if m.group(3) == "半" else float(m.group(3))
        u2 = (m.group(4) or "").lower()
        fam1, mult1 = _UNIT_LOOKUP.get(u1, (None, 1.0))
        fam2, mult2 = _UNIT_LOOKUP.get(u2, (None, 1.0))
        if fam1 and fam2 and fam1 != fam2:
            return None
        fam = fam1 or fam2
        if fam1 is None and fam2 is not None:
            mult1 = mult2
        elif fam2 is None and fam1 is not None:
            mult2 = mult1
        val = 0.5 * (v1 * mult1 + v2 * mult2)
        return (fam or "bare_range", val, True)

    # Check single value / half-open bound pattern: e.g. '15分钟以内', '2小时以上', '0天', '6天', '半小时以内'
    if m := _QUANT_SINGLE_RE.match(s):
        lead_q = (m.group(1) or "").lower()
        raw_num = m.group(2)
        unit = (m.group(3) or "").lower()
        trail_q = (m.group(4) or "").lower()
        if not unit and not lead_q and not trail_q:
            # Bare single number (e.g. '0' or '6') only allowed alongside ranged/unit siblings
            val_num = 0.5 if raw_num == "半" else float(raw_num)
            return (None, val_num, False)
        val_num = 0.5 if raw_num == "半" else float(raw_num)
        fam, mult = _UNIT_LOOKUP.get(unit, ("bare_range", 1.0))
        val = val_num * mult
        if lead_q in _LOWER_QUALIFIERS or trail_q in _LOWER_QUALIFIERS:
            val *= 0.5
        elif lead_q in _UPPER_QUALIFIERS or trail_q in _UPPER_QUALIFIERS:
            val *= 1.5
        return (fam, val, True)

    return None


def _parse_quantitative_interval_scale(raw_texts: list[str]) -> list[int] | None:
    """Recognize continuous binned numeric/unit scales (days, duration, counts, money, percentages, etc.)."""
    if not (3 <= len(raw_texts) <= 15):
        return None

    parsed: list[tuple[str | None, float, bool]] = []
    for text in raw_texts:
        item = _parse_single_quantitative_option(text)
        if item is None:
            return None
        parsed.append(item)

    families = {fam for fam, _, _ in parsed if fam is not None}
    if len(families) != 1:
        return None
    if not any(explicit for _, _, explicit in parsed):
        return None

    values = [val for _, val, _ in parsed]
    return _rank_monotonic(values)


def extract_option_texts(entry: Any, info: Any = None) -> list[str]:
    info_texts: list[Any] = []
    if info is not None:
        raw_info_texts = (
            info.get("option_texts")
            if isinstance(info, Mapping)
            else getattr(info, "option_texts", None)
        )
        if isinstance(raw_info_texts, (list, tuple)):
            info_texts = list(raw_info_texts)

    if info_texts:
        return [str(item or "").strip() for item in info_texts if str(item or "").strip()]

    raw_entry_texts = getattr(entry, "texts", None)
    if isinstance(raw_entry_texts, (list, tuple)):
        return [str(item or "").strip() for item in raw_entry_texts if str(item or "").strip()]
    return []


def infer_enhanced_ordinal_option_mapping(
    option_texts: Iterable[object],
) -> OrdinalOptionMapping | None:
    raw_texts = [str(item or "").strip() for item in list(option_texts or [])]
    raw_texts = [text for text in raw_texts if text]
    if len(raw_texts) < 2:
        return None

    direct = infer_ordinal_option_mapping(raw_texts)
    if direct is not None:
        return direct

    stripped_raw = [_strip_option_decorations(text) for text in raw_texts]
    if all(stripped_raw):
        stripped_direct = infer_ordinal_option_mapping(stripped_raw)
        if stripped_direct is not None:
            return stripped_direct

    collapsed_raw = [_collapse(text) for text in raw_texts]
    collapsed_stripped = [_collapse(text) for text in stripped_raw] if all(stripped_raw) else []

    candidates: list[list[int] | None] = [
        _parse_numeric_progression(raw_texts),
        _parse_embedded_score_tags(raw_texts),
        _parse_anchored_numeric_scale(raw_texts),
        _match_exact_groups(collapsed_raw),
        _match_exact_groups(collapsed_stripped) if collapsed_stripped else None,
        _match_generic_attitude_scale(collapsed_raw),
        _match_generic_attitude_scale(collapsed_stripped) if collapsed_stripped else None,
        _match_unipolar_ladder(collapsed_raw, _UNIPOLAR_FREQUENCY_MAP),
        _match_unipolar_ladder(collapsed_stripped, _UNIPOLAR_FREQUENCY_MAP)
        if collapsed_stripped
        else None,
        _match_unipolar_ladder(collapsed_raw, _UNIPOLAR_DEGREE_MAP),
        _match_unipolar_ladder(collapsed_stripped, _UNIPOLAR_DEGREE_MAP)
        if collapsed_stripped
        else None,
        _parse_periodic_frequency_scale(raw_texts),
        _parse_periodic_frequency_scale(stripped_raw) if all(stripped_raw) else None,
        _parse_quantitative_interval_scale(raw_texts),
        _parse_quantitative_interval_scale(stripped_raw) if all(stripped_raw) else None,
    ]
    for score_by_choice_index in candidates:
        if (
            score_by_choice_index is not None
            and len(score_by_choice_index) == len(raw_texts)
            and sorted(score_by_choice_index) == list(range(len(raw_texts)))
        ):
            return OrdinalOptionMapping(score_by_choice_index=score_by_choice_index)
    return None


__all__ = [
    "extract_option_texts",
    "infer_enhanced_ordinal_option_mapping",
]
