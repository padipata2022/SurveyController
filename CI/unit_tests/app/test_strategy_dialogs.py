from __future__ import annotations

from PySide6.QtWidgets import QApplication
from qfluentwidgets import CheckBox
from surveycore.core.questions.config import QuestionEntry
from surveycore.providers.contracts import SurveyQuestionMeta

from software.ui.pages.workbench.strategy.dimension_panel import DimensionGroupingPanel
from software.ui.pages.workbench.strategy.rule_panel import ConditionRulePanel
from software.ui.pages.workbench.strategy.utils import (
    build_question_label,
    normalize_question_type_code,
    to_int,
    to_int_list,
)


def _questions() -> list[SurveyQuestionMeta]:
    return [
        SurveyQuestionMeta(num=1, title="性别", type_code="3", option_texts=["男", "女"]),
        SurveyQuestionMeta(num=2, title="满意度", type_code="4", option_texts=["高", "低"]),
        SurveyQuestionMeta(
            num=3,
            title="矩阵",
            type_code="6",
            row_texts=["服务", "价格"],
            option_texts=["好", "差"],
        ),
        SurveyQuestionMeta(num=4, title="填空", type_code="1", option_texts=[]),
    ]


def _select(combo, value: int) -> None:
    idx = combo.findData(value)
    assert idx >= 0
    combo.setCurrentIndex(idx)


def test_strategy_panels_display_visible_numbers_and_keep_selection_ids(qtbot) -> None:
    info = [
        SurveyQuestionMeta(
            num=9, display_num=8, title="服务", type_code="5", option_texts=["1", "2", "3"]
        ),
        SurveyQuestionMeta(
            num=10, display_num=9, title="价格", type_code="5", option_texts=["1", "2", "3"]
        ),
    ]
    entries = [QuestionEntry("scale", [1, 1, 1], question_num=q.num) for q in info]
    dimensions = DimensionGroupingPanel()
    qtbot.addWidget(dimensions)
    dimensions.set_entries(entries, info)
    assert [row["question_num"] for row in dimensions._build_question_rows()] == [8, 9]
    assert [entry.question_num for entry in dimensions._entries] == [9, 10]

    rules = ConditionRulePanel()
    qtbot.addWidget(rules)
    rules.set_questions_info(info)
    index = rules.condition_question_combo.findData(9)
    assert rules.condition_question_combo.itemText(index).startswith("第8题")
    _select(rules.condition_question_combo, 9)
    assert rules.condition_question_combo.currentData() == 9
    assert rules.target_question_combo.currentData() == 10
    assert rules.target_question_combo.currentText().startswith("第9题")


def test_rule_helpers() -> None:
    assert (to_int("12"), to_int("bad", 5), to_int_list(["2", -1, "x", 2, 0])) == (12, 5, [0, 2])
    assert normalize_question_type_code(None) == ""
    assert (
        build_question_label(SurveyQuestionMeta(num=1, title="", type_code="5", is_rating=True))
        == "第1题 [评价题]"
    )


def test_condition_rule_panel_inline_editor_and_preview(monkeypatch, qtbot) -> None:
    panel = ConditionRulePanel()
    qtbot.addWidget(panel)
    panel.set_questions_info(_questions())

    warnings: list[str] = []
    monkeypatch.setattr(panel, "_toast", lambda msg, _level="warning": warnings.append(msg))

    assert "第 1 步" in panel.preview_label.text()
    assert panel._build_rule_from_editor() is None and warnings[-1] == "请先选择前置题目"

    _select(panel.condition_question_combo, 1)
    target_nums = [
        panel.target_question_combo.itemData(i)
        for i in range(1, panel.target_question_combo.count())
    ]
    assert target_nums == [2, 3]
    assert panel.target_question_combo.currentData() == 2

    _select(panel.target_question_combo, 3)
    assert not panel.target_row_host.isHidden() and panel.target_row_combo.count() == 3
    assert panel._build_rule_from_editor() is None and warnings[-1] == "请先选择后续矩阵行"

    _select(panel.target_row_combo, 0)
    assert panel._build_rule_from_editor() is None and warnings[-1] == "请至少点选一个前置选项"

    panel._condition_pills[0].setChecked(True)
    assert panel._build_rule_from_editor() is None and warnings[-1] == "请至少点选一个后续选项"

    panel.condition_mode_seg.setCurrentItem("not_selected")
    panel.action_mode_seg.setCurrentItem("must_not_select")
    panel._target_pills[1].setChecked(True)
    assert "→" in panel.preview_label.text()
    panel._on_save_rule()

    rules = panel.get_rules()
    assert len(rules) == 1
    assert panel.rule_list.count() == 1
    assert "第1题" in panel.rule_list.item(0).text()
    expected = {
        "condition_question_num": 1,
        "condition_mode": "not_selected",
        "condition_option_indices": [0],
        "target_question_num": 3,
        "target_row_index": 0,
        "action_mode": "must_not_select",
        "target_option_indices": [1],
    }
    assert {k: rules[0][k] for k in expected} == expected


def test_dimension_grouping_panel_direct_check_and_no_top_level_flash(monkeypatch, qtbot) -> None:
    panel = DimensionGroupingPanel()
    qtbot.addWidget(panel)
    panel.show()
    info = [
        SurveyQuestionMeta(num=1, title="服务体验", type_code="5", option_texts=["1", "2", "3"]),
        SurveyQuestionMeta(num=2, title="价格感知", type_code="5", option_texts=["1", "2", "3"]),
    ]
    entries = [
        QuestionEntry("scale", [1, 1, 1], question_num=1, question_title="服务体验"),
        QuestionEntry("scale", [1, 1, 1], question_num=2, question_title="价格感知"),
    ]
    panel.set_entries(entries, info)
    assert panel.group_list.count() == 2
    assert panel.group_list.item(0).text() == "全部题目 (2)"
    assert panel.group_list.item(1).text() == "未分组 (2)"

    before_visible_windows = {w for w in QApplication.topLevelWidgets() if w.isVisible()}
    panel.name_edit.setText("体验")
    panel._on_add_dimension()
    after_visible_windows = {w for w in QApplication.topLevelWidgets() if w.isVisible()}
    assert after_visible_windows == before_visible_windows

    assert panel.get_dimension_groups() == ["体验"]
    assert panel.group_list.count() == 3
    checks = panel.question_container.findChildren(CheckBox)
    assert len(checks) == 2

    checks[0].setChecked(True)
    assert panel._entries[0].dimension == "体验"
    assert panel.group_list.item(1).text() == "未分组 (1)"
    assert panel.group_list.item(2).text() == "体验 (1)"

    shown_actions: list[list[str]] = []
    monkeypatch.setattr(
        "software.ui.pages.workbench.strategy.dimension_panel.RoundMenu.exec",
        lambda self_menu, *_args, **_kwargs: shown_actions.append(
            [a.text() for a in self_menu.actions()]
        ),
    )
    panel.group_list.setCurrentRow(0)
    all_rect = panel.group_list.visualItemRect(panel.group_list.item(0))
    panel._on_group_context_menu(all_rect.center())
    assert shown_actions == []

    custom_rect = panel.group_list.visualItemRect(panel.group_list.item(2))
    panel._on_group_context_menu(custom_rect.center())
    assert panel.group_list.currentRow() == 2
    assert shown_actions == [["重命名维度", "删除维度"]]

    monkeypatch.setattr(
        "software.ui.pages.workbench.strategy.dimension_panel.MessageBox.exec",
        lambda _self: True,
    )
    panel._on_delete_dimension()
    after_delete_windows = {w for w in QApplication.topLevelWidgets() if w.isVisible()}
    assert after_delete_windows == before_visible_windows
    assert panel.get_dimension_groups() == []
    assert panel._entries[0].dimension is None


def test_dimension_grouping_panel_search_filter_manual_single_and_batch_actions(qtbot) -> None:
    panel = DimensionGroupingPanel()
    qtbot.addWidget(panel)
    info = [
        SurveyQuestionMeta(num=1, title="性别", type_code="3", option_texts=["男", "女"]),
        SurveyQuestionMeta(
            num=2,
            title="AI界面直观",
            type_code="3",
            option_texts=["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
        ),
        SurveyQuestionMeta(
            num=3,
            title="AI响应速度",
            type_code="3",
            option_texts=["1. 非常不同意", "2. 不同意", "3. 一般", "4. 同意", "5. 非常同意"],
        ),
        SurveyQuestionMeta(
            num=4,
            title="学习方式偏好",
            type_code="3",
            option_texts=["线下课堂", "线上直播", "录播回放"],
        ),
        SurveyQuestionMeta(num=5, title="满意度下拉", type_code="7", option_texts=["1", "2", "3"]),
    ]
    entries = [
        QuestionEntry("single", [1, 1], question_num=1, question_title="性别", option_count=2),
        QuestionEntry("single", [1] * 5, question_num=2, question_title="AI界面直观", option_count=5),
        QuestionEntry("single", [1] * 5, question_num=3, question_title="AI响应速度", option_count=5),
        QuestionEntry("single", [1] * 3, question_num=4, question_title="学习方式偏好", option_count=3),
        QuestionEntry("dropdown", [1] * 3, question_num=5, question_title="满意度下拉", option_count=3),
    ]
    panel.set_entries(entries, info)

    # Auto mode picks up Q2, Q3 (enhanced ordinal singles) and Q5 (dropdown), skipping Q1 & Q4.
    assert panel.group_list.item(0).text() == "全部题目 (3)"

    panel.name_edit.setText("AI使用体验")
    panel._on_add_dimension()
    assert panel.get_dimension_groups() == ["AI使用体验"]

    # Range search + batch select visible.
    panel.search_edit.setText("Q2-Q3")
    assert len(panel.question_container.findChildren(CheckBox)) == 2
    panel.select_visible_btn.click()
    assert panel._entries[1].dimension == "AI使用体验"
    assert panel._entries[2].dimension == "AI使用体验"
    assert panel._entries[4].dimension is None

    # Switch to all_single so nominal Q4 can also be grouped manually.
    panel.search_edit.clear()
    panel.set_type_filter("all_single")
    assert panel.group_list.item(0).text() == "全部题目 (5)"

    panel.search_edit.setText("线下课堂")
    checks = panel.question_container.findChildren(CheckBox)
    assert len(checks) == 1
    checks[0].setChecked(True)
    assert panel._entries[3].dimension == "AI使用体验"

    # Once grouped, Q4 remains visible even after switching back to default auto filter.
    panel.search_edit.clear()
    panel.set_type_filter("auto")
    assert panel.group_list.item(0).text() == "全部题目 (4)"

    # Batch clear currently visible items matching a query.
    panel.search_edit.setText("AI")
    panel.clear_visible_btn.click()
    assert panel._entries[1].dimension is None
    assert panel._entries[2].dimension is None
    assert panel._entries[3].dimension == "AI使用体验"


def test_dimension_panel_sem_subtabs_reverse_and_click_path_structure(qtbot) -> None:
    panel = DimensionGroupingPanel()
    qtbot.addWidget(panel)
    info = [
        SurveyQuestionMeta(
            num=i,
            title=f"题{i}",
            type_code="3",
            option_texts=["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
        )
        for i in range(1, 7)
    ]
    entries = [
        QuestionEntry(
            "single",
            [1.0] * 5,
            question_num=i,
            question_title=f"题{i}",
            option_count=5,
            dimension="体验" if i <= 3 else "意愿",
        )
        for i in range(1, 7)
    ]
    panel.set_entries(entries, info)
    panel.set_dimension_groups(["体验", "意愿"])
    # Preserve Run Setup SEM settings while Strategy edits model structure
    panel.set_sem_config(
        {
            "enabled": True,
            "paradigm": "pls_sem",
            "locked_seed": 12345,
            "locked_sample_count": 120,
            "locked_signature": "sig-keep",
        }
    )

    # Mark Q3 as reverse-coded
    panel._on_reverse_toggled(3, True)
    assert 3 in panel.get_sem_config()["reverse_question_nums"]

    # Switch to structure tab (always editable) and click-to-link path 体验 -> 意愿
    panel._on_sub_nav_changed("sem_config")
    panel.sem_config_panel.path_beta_spin.setValue(0.45)
    panel.sem_config_panel._path_pills["体验"].click()
    assert panel.sem_config_panel._selected_path_source == "体验"
    panel.sem_config_panel._path_pills["意愿"].click()
    sem_dict = panel.get_sem_config()
    assert sem_dict["enabled"] is True
    assert sem_dict["locked_seed"] == 12345
    assert len(sem_dict["paths"]) == 1
    assert sem_dict["paths"][0]["source"] == "体验"
    assert sem_dict["paths"][0]["target"] == "意愿"
    assert sem_dict["paths"][0]["beta"] == 0.45


def test_dimension_panel_toggle_preserves_widgets_and_scroll_position(qtbot) -> None:
    panel = DimensionGroupingPanel()
    panel.setFixedSize(960, 360)
    qtbot.addWidget(panel)
    panel.show()
    info = [
        SurveyQuestionMeta(
            num=i,
            title=f"【生成式AI使用体验】这是一个较长的测试题干内容用于校验换行与防遮挡-{i}",
            type_code="3",
            option_texts=["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
        )
        for i in range(1, 21)
    ]
    entries = [
        QuestionEntry(
            "single", [1.0] * 5, question_num=i, question_title=info[i - 1].title, option_count=5
        )
        for i in range(1, 21)
    ]
    panel.set_entries(entries, info)
    panel.name_edit.setText("自愿程度")
    panel._on_add_dimension()
    qtbot.wait(30)
    QApplication.processEvents()

    sb = panel.question_scroll.verticalScrollBar()
    assert sb.maximum() > 50
    sb.setValue(sb.maximum())
    before_scroll = sb.value()
    checks_before = panel.question_container.findChildren(CheckBox)
    target_check = checks_before[-1]

    target_check.setChecked(True)
    qtbot.wait(30)
    QApplication.processEvents()

    assert panel._entries[-1].dimension == "自愿程度"
    assert panel.group_list.item(2).text() == "自愿程度 (1)"
    # Widget was updated in-place without rebuilding or jumping scroll bar
    assert target_check in panel.question_container.findChildren(CheckBox)
    assert abs(sb.value() - before_scroll) <= 2


def test_sem_config_panel_click_to_link_mediation_and_moderation(qtbot) -> None:
    panel = DimensionGroupingPanel()
    qtbot.addWidget(panel)
    dims = ["AI体验", "感知有用性", "技术焦虑", "持续意愿"]
    info = [
        SurveyQuestionMeta(
            num=i,
            title=f"题{i}",
            type_code="3",
            option_texts=["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
        )
        for i in range(1, 13)
    ]
    entries = [
        QuestionEntry(
            "single",
            [1.0] * 5,
            question_num=i,
            question_title=f"题{i}",
            option_count=5,
            dimension=dims[(i - 1) // 3],
        )
        for i in range(1, 13)
    ]
    panel.set_entries(entries, info)
    panel.set_dimension_groups(dims)
    panel._on_sub_nav_changed("sem_config")
    sem_panel = panel.sem_config_panel

    # Click pills: AI体验 -> 感知有用性 and 感知有用性 -> 持续意愿 (mediation chain)
    sem_panel.path_beta_spin.setValue(0.45)
    sem_panel._path_pills["AI体验"].click()
    sem_panel._path_pills["感知有用性"].click()

    # Also test clicking canvas node directly: 感知有用性 -> 持续意愿
    sem_panel.path_canvas.nodeClicked.emit("感知有用性")
    sem_panel.path_canvas.nodeClicked.emit("持续意愿")
    assert len(panel.get_sem_config()["paths"]) == 2
    assert "AI体验 → 感知有用性 → 持续意愿" in sem_panel.mediation_summary_label.text()

    # Click edge pill + moderator W pill to add moderation
    sem_panel._mod_edge_pills[("感知有用性", "持续意愿")].click()
    sem_panel.mod_beta_spin.setValue(-0.20)
    sem_panel._mod_w_pills["技术焦虑"].click()
    mods = panel.get_sem_config()["moderations"]
    assert len(mods) == 1
    assert mods[0]["moderator"] == "技术焦虑"
    assert mods[0]["predictor"] == "感知有用性"
    assert mods[0]["outcome"] == "持续意愿"

    # Clicking the same W pill again toggles it off
    sem_panel._mod_w_pills["技术焦虑"].click()
    assert panel.get_sem_config()["moderations"] == []
