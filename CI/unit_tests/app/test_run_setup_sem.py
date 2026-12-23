from __future__ import annotations

from surveycore.core.questions.config import QuestionEntry
from surveycore.providers.contracts import SurveyQuestionMeta

from CI.unit_tests.app._helpers import make_workbench_presenter
from software.core.config.schema import RuntimeConfig
from software.core.psychometrics.sem_spec import (
    CONTROL_MODE_BASIC,
    CONTROL_MODE_CB_SEM,
    CONTROL_MODE_PLS_SEM,
)


def _sample_sem_survey() -> tuple[list[QuestionEntry], list[SurveyQuestionMeta]]:
    dims = ["AI体验", "持续意愿"]
    entries: list[QuestionEntry] = []
    infos: list[SurveyQuestionMeta] = []
    q = 1
    for dim in dims:
        for i in range(4):
            entries.append(
                QuestionEntry(
                    question_type="single",
                    probabilities=[1.0] * 5,
                    option_count=5,
                    question_num=q,
                    question_title=f"{dim}-题{i + 1}",
                    dimension=dim,
                )
            )
            infos.append(
                SurveyQuestionMeta(
                    num=q,
                    title=f"{dim}-题{i + 1}",
                    type_code="3",
                    options=5,
                    option_texts=["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
                )
            )
            q += 1
    return entries, infos


def test_run_setup_reliability_sem_card_modes_intervals_simulation_lock_and_conflicts(
    monkeypatch, qtbot
) -> None:
    presenter, _, _ = make_workbench_presenter(monkeypatch, qtbot)
    entries, infos = _sample_sem_survey()
    presenter.apply_config(
        RuntimeConfig(
            url="https://wj.qq.com/s2/demo",
            survey_provider="qq",
            target=120,
            dimension_groups=["AI体验", "持续意愿"],
            question_entries=entries,
            questions_info=infos,
            answer_rules=[
                {
                    "condition_question_num": 1,
                    "condition_mode": "selected",
                    "condition_option_indices": [0],
                    "target_question_num": 5,
                    "action_mode": "must_select",
                    "target_option_indices": [4],
                }
            ],
        )
    )

    run_panel = presenter.dashboard.run_setup_panel
    card = run_panel.reliability_card

    # Initially in basic_alpha mode
    assert card.mode_seg.currentRouteKey() == CONTROL_MODE_BASIC
    assert not card.basic_section.isHidden()
    assert card.sem_section.isHidden()

    # Add structural path + reverse item in Strategy first
    dim_panel = presenter.strategy_page.dimension_panel
    dim_panel._on_reverse_toggled(4, True)
    dim_panel._on_sub_nav_changed("sem_config")
    dim_panel.sem_config_panel.path_beta_spin.setValue(0.45)
    dim_panel.sem_config_panel._path_pills["AI体验"].click()
    dim_panel.sem_config_panel._path_pills["持续意愿"].click()

    # Switch to PLS-SEM mode in Run Setup; Strategy structure must be preserved!
    card.mode_seg.setCurrentItem(CONTROL_MODE_PLS_SEM)
    snap = presenter.state.snapshot()
    assert snap.sem_config["enabled"] is True
    assert snap.sem_config["paradigm"] == "pls_sem"
    assert snap.sem_config["reverse_question_nums"] == [4]
    assert len(snap.sem_config["paths"]) == 1
    assert not card.sem_section.isHidden()
    assert card.basic_section.isHidden()

    # Live model summary & rule conflict warning & auto-linked N
    assert "N=120" in card.simulate_btn.text()
    assert "2 个维度" in card.model_summary_label.text()
    assert not card.conflict_warning_label.isHidden()
    assert "Q5" in card.conflict_warning_label.text()

    # Edit interval [lo, hi] for alpha
    lo_spin, hi_spin = card._range_spins["alpha"]
    lo_spin.setValue(0.74)
    hi_spin.setValue(0.91)
    assert presenter.state.snapshot().sem_config["metric_ranges"]["alpha"] == [0.74, 0.91]

    # Run simulation using target_spin N=120; report auto-expands inline
    result = card.run_simulation()
    assert result is not None
    assert result.sample_count == 120
    assert not card.report_container.isHidden()
    assert card.report_widget.rel_table.rowCount() == 2
    assert card.report_widget.path_table.rowCount() == 1
    assert card.lock_btn.isEnabled()
    assert card.export_csv_btn.isEnabled()
    assert card.export_xlsx_btn.isEnabled()

    # Collapse and re-expand inline report
    card.toggle_report_btn.click()
    assert card.report_container.isHidden()
    card.toggle_report_btn.click()
    assert not card.report_container.isHidden()

    # Lock sample for runtime
    card.lock_btn.click()
    locked_sem = presenter.state.snapshot().sem_config
    assert locked_sem["locked_seed"] == result.seed
    assert locked_sem["locked_sample_count"] == 120
    assert locked_sem["locked_signature"] == result.signature
    assert "已锁定" in card.lock_status_label.text()

    # Changing target_spin auto-updates button N and flags lock N mismatch
    run_panel.target_spin.setValue(150)
    assert "N=150" in card.simulate_btn.text()
    assert "不一致" in card.lock_status_label.text()

    # Switching to CB-SEM loads CB-SEM range cells (CFI/TLI/RMSEA visible, rho_a/vif hidden)
    card.mode_seg.setCurrentItem(CONTROL_MODE_CB_SEM)
    assert presenter.state.snapshot().sem_config["paradigm"] == "cb_sem"
    assert not card._range_cells["cfi"].isHidden()
    assert not card._range_cells["rmsea"].isHidden()
    assert card._range_cells["rho_a"].isHidden()
    assert card._range_cells["vif"].isHidden()
    # Strategy structure still intact after switching mode in Run Setup!
    assert len(presenter.state.snapshot().sem_config["paths"]) == 1
    assert presenter.state.snapshot().sem_config["reverse_question_nums"] == [4]
