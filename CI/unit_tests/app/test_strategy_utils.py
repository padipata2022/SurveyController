import pytest
from surveycore.core.questions.config import QuestionEntry
from surveycore.providers.contracts import SurveyQuestionMeta

from software.app.config import DIMENSION_UNGROUPED
from software.core.psychometrics.ordinal import infer_enhanced_ordinal_option_mapping
from software.ui.pages.workbench.strategy.utils import (
    build_question_label,
    build_short_question_label,
    entry_dimension_label,
    matches_dimension_search,
    parse_question_num_filter,
    question_can_manually_group,
    question_supports_dimension_grouping,
    sanitize_dimension_groups,
    summarize_bias,
    summarize_option_preview,
)


def test_strategy_labels_use_display_number_without_changing_lookup_key():
    question = SurveyQuestionMeta(num=10, display_num=9, title="注意力检测", type_code="3")
    assert build_question_label(question) == "第9题：注意力检测 [单选题]"
    assert build_short_question_label({10: question}, 10) == "第9题 注意力检测"
    assert question.num == 10


def test_dimension_groups_keep_declared_order_and_append_missing_groups():
    entries = [QuestionEntry("scale", None, dimension=name) for name in [" B ", None, "C"]]
    assert entry_dimension_label(entries[1]) == DIMENSION_UNGROUPED
    assert sanitize_dimension_groups([" B ", "A", "", DIMENSION_UNGROUPED, "B"], entries) == [
        "B",
        "A",
        "C",
    ]


def test_ordinal_grouping_prefers_survey_labels_over_entry_texts():
    entry = QuestionEntry(
        "single", None, texts=["非常不满意", "不满意", "一般", "满意", "非常满意"]
    )
    info = SurveyQuestionMeta(num=1, title="城市", type_code="3", option_texts=["北京", "上海"])
    assert question_supports_dimension_grouping(entry)
    assert not question_supports_dimension_grouping(entry, info)
    assert not question_supports_dimension_grouping(QuestionEntry("text", None))
    assert question_supports_dimension_grouping(QuestionEntry("matrix", None))


@pytest.mark.parametrize(
    ("bias", "expected"),
    [
        ([], "自定义"),
        (["LEFT", " left ", ""], "偏左"),
        (["left", "right"], "按行预设"),
        ("center", "居中"),
        ("other", "other"),
    ],
)
def test_bias_summary_distinguishes_mixed_rows(bias, expected):
    assert summarize_bias(QuestionEntry("matrix", None, psycho_bias=bias)) == expected


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        # 4-point Likert, frequency, anchored, and continuous day intervals
        (["非常不同意", "不太同意", "比较同意", "非常同意"], [0, 1, 2, 3]),
        (["完全不符合", "比较不符合", "比较符合", "完全符合"], [0, 1, 2, 3]),
        (["从不", "很少", "有时", "经常"], [0, 1, 2, 3]),
        (["0天", "1-2天", "3-5天", "6天"], [0, 1, 2, 3]),
        (["1 非常不同意", "2", "3", "4 非常同意"], [0, 1, 2, 3]),
        # 5-point Likert, periodic frequency, and continuous duration intervals
        (["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"], [0, 1, 2, 3, 4]),
        (["完全符合", "比较符合", "一般", "比较不符合", "完全不符合"], [4, 3, 2, 1, 0]),
        (["1. 非常不同意", "2. 不同意", "3. 一般", "4. 同意", "5. 非常同意"], [0, 1, 2, 3, 4]),
        (["非常不同意（1分）", "不太同意（2分）", "一般（3分）", "比较同意（4分）", "非常同意（5分）"], [0, 1, 2, 3, 4]),
        (["每月少于1次或从不", "每月1-2次", "每周1-2次", "每天1-2次", "每天多次"], [0, 1, 2, 3, 4]),
        (["15分钟以内", "15-30分钟", "30-60分钟", "1-2小时", "2小时以上"], [0, 1, 2, 3, 4]),
        (["1000元以下", "1000-3000元", "3000-5000元", "5000-8000元", "8000元以上"], [0, 1, 2, 3, 4]),
        (["0-20%", "21%-40%", "41%-60%", "61%-80%", "81%-100%"], [0, 1, 2, 3, 4]),
        # 6-point Likert (Chinese, English, bipolar degree, anchored, reversed)
        (["非常不同意", "比较不同意", "有点不同意", "有点同意", "比较同意", "非常同意"], [0, 1, 2, 3, 4, 5]),
        (["完全不同意", "很不同意", "比较不同意", "比较同意", "很同意", "完全同意"], [0, 1, 2, 3, 4, 5]),
        (["非常不同意", "不同意", "比较不同意", "比较同意", "同意", "非常同意"], [0, 1, 2, 3, 4, 5]),
        (["极低", "很低", "较低", "较高", "很高", "极高"], [0, 1, 2, 3, 4, 5]),
        (["Strongly Disagree", "Disagree", "Slightly Disagree", "Slightly Agree", "Agree", "Strongly Agree"], [0, 1, 2, 3, 4, 5]),
        (["1 完全不同意", "2", "3", "4", "5", "6 完全同意"], [0, 1, 2, 3, 4, 5]),
        (["非常同意", "比较同意", "有点同意", "有点不同意", "比较不同意", "非常不同意"], [5, 4, 3, 2, 1, 0]),
        # 7-point Likert (with 一般/中立, frequency, bipolar numeric, anchored)
        (["非常不同意", "比较不同意", "有点不同意", "一般", "有点同意", "比较同意", "非常同意"], [0, 1, 2, 3, 4, 5, 6]),
        (["非常不同意", "比较不同意", "有点不同意", "中立", "有点同意", "比较同意", "非常同意"], [0, 1, 2, 3, 4, 5, 6]),
        (["完全不符合", "很不符合", "不太符合", "一般", "比较符合", "很符合", "完全符合"], [0, 1, 2, 3, 4, 5, 6]),
        (["从不", "每月不到1次", "每月1-3次", "每周1-2次", "每周3-4次", "几乎每天", "每天多次"], [0, 1, 2, 3, 4, 5, 6]),
        (["1 完全不符合", "2", "3", "4 一般", "5", "6", "7 完全符合"], [0, 1, 2, 3, 4, 5, 6]),
        (["-3 非常不同意", "-2", "-1", "0 中立", "+1", "+2", "+3 非常同意"], [0, 1, 2, 3, 4, 5, 6]),
        (["7 非常同意", "6", "5", "4", "3", "2", "1 非常不同意"], [6, 5, 4, 3, 2, 1, 0]),
        # 9-point & 11-point NPS continuous anchored scales
        (["1 极不同意", "2", "3", "4", "5 中立", "6", "7", "8", "9 极同意"], [0, 1, 2, 3, 4, 5, 6, 7, 8]),
        (["0 非常不可能", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10 非常可能"], list(range(11))),
        (["Strongly Disagree", "Disagree", "Neutral", "Agree", "Strongly Agree"], [0, 1, 2, 3, 4]),
        (["从不", "很少", "有时", "经常", "总是"], [0, 1, 2, 3, 4]),
    ],
)
def test_enhanced_ordinal_mapping_recognizes_common_likert_variants(options, expected):
    mapping = infer_enhanced_ordinal_option_mapping(options)
    assert mapping is not None
    assert mapping.score_by_choice_index == expected


@pytest.mark.parametrize(
    "options",
    [
        ["男", "女"],
        ["北京", "上海", "广州", "深圳"],
        ["1. 大一", "2. 大二", "3. 大三", "4. 大四"],
        ["A. 苹果", "B. 香蕉", "C. 橘子"],
        ["理工农医类", "人文社科与经管类", "艺术与体育类", "综合行政与党政管理"],
        ["正高级（教授/研究员等）", "副高级（副教授等）", "中级（讲师等）", "初级（助教等）", "未定级或其他"],
        ["是", "否（结束作答）"],
    ],
)
def test_enhanced_ordinal_mapping_rejects_non_ordinal_options(options):
    assert infer_enhanced_ordinal_option_mapping(options) is None


def test_dimension_grouping_supports_dropdown_dict_meta_and_manual_single():
    assert question_supports_dimension_grouping(QuestionEntry("dropdown", None))

    likert_entry = QuestionEntry("single", None, option_count=5)
    likert_dict_meta = {
        "num": 3,
        "title": "AI使用顺畅度",
        "option_texts": ["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
    }
    assert question_supports_dimension_grouping(likert_entry, likert_dict_meta)

    freq_single = QuestionEntry("single", None, option_count=3)
    freq_meta = SurveyQuestionMeta(
        num=4, title="使用频率", type_code="3", option_texts=["每天", "每周", "每月"]
    )
    assert question_supports_dimension_grouping(freq_single, freq_meta)

    nominal_single = QuestionEntry("single", None, option_count=3)
    nominal_meta = SurveyQuestionMeta(
        num=5, title="授课方式", type_code="3", option_texts=["线下课堂", "线上直播", "录播回放"]
    )
    assert not question_supports_dimension_grouping(nominal_single, nominal_meta)
    assert question_can_manually_group(nominal_single, nominal_meta)
    assert summarize_option_preview(likert_dict_meta["option_texts"]) == "完全不符合 ~ 完全符合 (5项)"


def test_dimension_search_supports_qnum_ranges_options_and_types():
    assert parse_question_num_filter("Q5-Q8") == {5, 6, 7, 8}
    assert parse_question_num_filter("第3题, 第5题") == {3, 5}
    assert parse_question_num_filter("AI体验") is None

    row = {
        "question_num": 6,
        "title": "我喜欢使用AI辅助学习",
        "type_label": "量表型单选",
        "group_name": "AI使用体验",
        "option_texts": ["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
    }
    assert matches_dimension_search(row, "Q6")
    assert matches_dimension_search(row, "第6题")
    assert matches_dimension_search(row, "5-8")
    assert matches_dimension_search(row, "完全符合")
    assert matches_dimension_search(row, "量表型单选 AI")
    assert not matches_dimension_search(row, "7-10")
    assert not matches_dimension_search(row, "矩阵")
