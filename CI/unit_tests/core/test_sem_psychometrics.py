from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from openpyxl import load_workbook
from surveycore.core.engine.provider_common import provider_run_context
from surveycore.core.questions.config import QuestionEntry
from surveycore.core.task import ExecutionState
from surveycore.providers.answering.builders import (
    build_choice_action,
    build_matrix_action,
    build_score_action,
)
from surveycore.providers.contracts import ensure_survey_question_metas

from software.core.config.codec import deserialize_runtime_config, serialize_runtime_config
from software.core.config.schema import RuntimeConfig
from software.core.engine.runtime_preparation import prepare_execution_artifacts
from software.core.psychometrics import (
    CONTROL_MODE_BASIC,
    CONTROL_MODE_CB_SEM,
    CONTROL_MODE_PLS_SEM,
    PARADIGM_CB_SEM,
    PARADIGM_PLS_SEM,
    DimensionSemConfig,
    ModerationSpec,
    SemConfig,
    StructuralPathSpec,
    compute_sem_signature,
    detect_mediation_chains,
    evaluate_sem_diagnostics,
    export_sem_simulation_csv,
    export_sem_simulation_excel,
    find_rule_conflicts_with_sem,
    run_pls_sem_path_weighting,
    simulate_sem_dataset,
    topological_sort_dimensions,
)


def _make_four_dim_survey() -> tuple[list[QuestionEntry], list[dict[str, object]]]:
    dims = ["AI体验", "感知有用性", "技术焦虑", "持续意愿"]
    entries: list[QuestionEntry] = []
    infos: list[dict[str, object]] = []
    q = 1
    for dim in dims:
        for idx in range(4):
            entries.append(
                QuestionEntry(
                    question_type="single",
                    probabilities=[1.0] * 5,
                    option_count=5,
                    question_num=q,
                    question_title=f"{dim}-题{idx + 1}",
                    dimension=dim,
                )
            )
            infos.append(
                {
                    "num": q,
                    "title": f"{dim}-题{idx + 1}",
                    "provider": "qq",
                    "options": 5,
                    "option_texts": ["完全不符合", "比较不符合", "一般", "比较符合", "完全符合"],
                }
            )
            q += 1
    return entries, infos


def test_topological_sort_cycle_and_mediation_detection() -> None:
    paths = [
        StructuralPathSpec("X", "M", 0.45),
        StructuralPathSpec("M", "Y", 0.40),
        StructuralPathSpec("X", "Y", 0.20),
    ]
    order, has_cycle, cycle_dims = topological_sort_dimensions(["Y", "M", "X"], paths)
    assert not has_cycle and cycle_dims == []
    assert order.index("X") < order.index("M") < order.index("Y")
    assert detect_mediation_chains(paths) == [("X", "M", "Y", True)]

    cyclic = [*paths, StructuralPathSpec("Y", "X", 0.30)]
    _, is_cyclic, cyc = topological_sort_dimensions(["X", "M", "Y"], cyclic)
    assert is_cyclic and set(cyc) == {"X", "M", "Y"}


def test_sem_config_legacy_migration_modes_and_rule_conflicts() -> None:
    # Legacy single-threshold JSON migrates into [low, high] metric_ranges
    migrated = SemConfig.from_dict(
        {
            "enabled": True,
            "paradigm": "pls_sem",
            "global_thresholds": {"alpha_min": 0.78, "cr_min": 0.80, "cr_max": 0.93, "htmt_max": 0.82},
        }
    )
    ranges = migrated.effective_ranges()
    assert ranges["alpha"][0] == pytest.approx(0.78)
    assert ranges["cr"] == pytest.approx((0.80, 0.93))
    assert ranges["htmt"][1] == pytest.approx(0.82)
    assert migrated.control_mode == CONTROL_MODE_PLS_SEM

    migrated.set_control_mode(CONTROL_MODE_BASIC)
    assert migrated.enabled is False and migrated.control_mode == CONTROL_MODE_BASIC

    migrated.set_control_mode(CONTROL_MODE_CB_SEM)
    assert migrated.enabled is True and migrated.control_mode == CONTROL_MODE_CB_SEM
    assert migrated.effective_ranges()["cfi"][0] == pytest.approx(0.92)

    entries, _ = _make_four_dim_survey()
    rules = [
        {"condition_question_num": 1, "target_question_num": 5},
        {"condition_question_num": 2, "target_question_num": 99},
    ]
    assert find_rule_conflicts_with_sem(rules, entries) == [5]


def test_pls_sem_smartpls4_solver_mediation_moderation_reverse_and_3sheet_export(
    tmp_path: Path,
) -> None:
    entries, infos = _make_four_dim_survey()
    cfg = SemConfig(
        enabled=True,
        paradigm=PARADIGM_PLS_SEM,
        dimension_settings={
            "AI体验": DimensionSemConfig(mean_preset="high"),
            "技术焦虑": DimensionSemConfig(mean_preset="low"),
        },
        reverse_question_nums=[4],
        paths=[
            StructuralPathSpec("AI体验", "感知有用性", 0.45),
            StructuralPathSpec("感知有用性", "持续意愿", 0.42),
            StructuralPathSpec("AI体验", "持续意愿", 0.25),
            StructuralPathSpec("技术焦虑", "持续意愿", -0.22),
        ],
        moderations=[ModerationSpec("AI体验", "技术焦虑", "持续意愿", -0.20)],
    )
    res = simulate_sem_dataset(entries, infos, cfg, sample_count=250)
    r = res.report
    assert r.overall_passed
    assert r.fornell_larcker_passed
    assert r.htmt_passed and r.htmt_max <= cfg.effective_ranges()["htmt"][1]
    assert r.efa.available and r.efa.passed and r.efa.kmo >= 0.70
    assert len(r.path_results) == 4 and all(p.passed for p in r.path_results)
    assert len(r.mediation_results) == 1 and r.mediation_results[0].passed
    assert len(r.moderation_results) == 1 and r.moderation_results[0].passed

    # Verify SmartPLS 4 solver directly converges and matches report values
    dim_cols = {
        dim: [i for i, spec in enumerate(res.item_specs) if spec.dimension == dim]
        for dim in r.dimensions_order
    }
    pls_fit = run_pls_sem_path_weighting(
        res.scored_matrix,
        r.dimensions_order,
        dim_cols,
        cfg.paths,
    )
    assert pls_fit.converged
    for d in r.dimension_results:
        assert d.cr == pytest.approx(pls_fit.cr[d.dimension], abs=1e-6)
        assert d.rho_a == pytest.approx(pls_fit.rho_a[d.dimension], abs=1e-6)
        assert d.ave == pytest.approx(pls_fit.ave[d.dimension], abs=1e-6)

    # Reverse-coded Q4 (col index 3) must be flipped relative to positive scored_matrix
    assert np.all(res.raw_likert_matrix[:, 3] + res.scored_matrix[:, 3].astype(int) == 6)
    # High vs low mean presets
    ai_mean = next(d.mean for d in r.dimension_results if d.dimension == "AI体验")
    anx_mean = next(d.mean for d in r.dimension_results if d.dimension == "技术焦虑")
    assert ai_mean > 3.2 and anx_mean < 2.8

    csv_path = export_sem_simulation_csv(res, tmp_path / "out.csv")
    assert csv_path.exists() and len(csv_path.read_text(encoding="utf-8-sig").splitlines()) == 251

    xlsx_path = export_sem_simulation_excel(res, tmp_path / "out.xlsx")
    wb = load_workbook(xlsx_path)
    assert wb.sheetnames == ["模拟数据", "反向校正数据", "信效度诊断"]
    assert wb["模拟数据"].max_row == 251
    assert wb["反向校正数据"].max_row == 251
    # Check Q4 reverse coding between sheet 1 (raw) and sheet 2 (reverse-corrected)
    raw_q4 = wb["模拟数据"].cell(2, 5).value
    scored_q4 = wb["反向校正数据"].cell(2, 5).value
    assert int(raw_q4) + int(scored_q4) == 6


def test_cb_sem_model_passes_ml_cfa_fit_and_matrix_rows() -> None:
    entries = [
        QuestionEntry(
            question_type="matrix",
            probabilities=[[1.0] * 5 for _ in range(3)],
            option_count=5,
            rows=3,
            question_num=1,
            question_title="体验矩阵",
            dimension="体验",
        ),
        QuestionEntry(
            question_type="matrix",
            probabilities=[[1.0] * 5 for _ in range(3)],
            option_count=5,
            rows=3,
            question_num=2,
            question_title="意愿矩阵",
            dimension="意愿",
        ),
    ]
    infos = [
        {"num": 1, "title": "体验矩阵", "options": 5, "rows": 3, "row_texts": ["r1", "r2", "r3"]},
        {"num": 2, "title": "意愿矩阵", "options": 5, "rows": 3, "row_texts": ["r1", "r2", "r3"]},
    ]
    cfg = SemConfig(
        enabled=True,
        paradigm=PARADIGM_CB_SEM,
        paths=[StructuralPathSpec("体验", "意愿", 0.45)],
    )
    res = simulate_sem_dataset(entries, infos, cfg, sample_count=220)
    assert res.report.cb_fit.available
    assert res.report.cb_fit.passed
    assert res.report.cb_fit.cfi >= 0.90
    assert res.report.cb_fit.rmsea <= 0.08
    plan = res.to_joint_plan()
    assert plan.sample_count == 220
    assert plan.get_choice(0, 1, 0) in range(5)
    assert plan.get_choice(0, 2, 2) in range(5)


def test_sem_config_codec_roundtrip_and_runtime_locked_injection() -> None:
    entries, infos = _make_four_dim_survey()
    sem_cfg = SemConfig(
        enabled=True,
        paradigm=PARADIGM_PLS_SEM,
        reverse_question_nums=[4],
        paths=[StructuralPathSpec("AI体验", "感知有用性", 0.45)],
    )
    sim = simulate_sem_dataset(entries, infos, sem_cfg, sample_count=60, seed=424242)
    sem_cfg.locked_seed = sim.seed
    sem_cfg.locked_sample_count = 60
    sem_cfg.locked_signature = compute_sem_signature(sem_cfg, entries, infos, 60)

    cfg = RuntimeConfig(
        url="https://wj.qq.com/s2/demo",
        survey_title="SEM持久化测试",
        survey_provider="qq",
        target=60,
        threads=2,
        dimension_groups=["AI体验", "感知有用性", "技术焦虑", "持续意愿"],
        sem_config=sem_cfg.to_dict(),
        question_entries=entries,
        questions_info=infos,
    )
    payload = serialize_runtime_config(cfg)
    restored = deserialize_runtime_config(payload)
    assert restored.sem_config["enabled"] is True
    assert restored.sem_config["locked_seed"] == 424242
    assert restored.sem_config["reverse_question_nums"] == [4]

    with patch(
        "software.core.engine.runtime_preparation.build_enabled_reverse_fill_spec",
        return_value=None,
    ):
        tpl = prepare_execution_artifacts(restored).execution_config_template

    plan = tpl.joint_psychometric_answer_plan
    assert plan is not None
    assert plan.sample_count == 60
    expected_plan = sim.to_joint_plan()
    assert plan.answers_by_sample[0] == expected_plan.answers_by_sample[0]
    assert plan.answers_by_sample[59] == expected_plan.answers_by_sample[59]

    # Invalid cycle raises clear ValueError
    bad_cfg = SemConfig(
        enabled=True,
        paths=[
            StructuralPathSpec("AI体验", "感知有用性", 0.4),
            StructuralPathSpec("感知有用性", "AI体验", 0.4),
        ],
    )
    with pytest.raises(ValueError, match="环路"):
        simulate_sem_dataset(entries, infos, bad_cfg, sample_count=60)


def test_end_to_end_zero_deviation_raw_data_fidelity_through_builders() -> None:
    """Submitted answers via surveycore builders must match SEM matrix with 0 deviation even with 0-weight options."""
    # Mix single (including zero-weight & extreme skewed weights), dropdown, scale, and matrix
    entries = [
        QuestionEntry(
            question_type="single",
            probabilities=[0.0, 1.0, 1.0, 1.0, 0.0],  # zero weights on options 0 and 4!
            option_count=5,
            question_num=1,
            question_title="体验1",
            dimension="体验",
        ),
        QuestionEntry(
            question_type="single",
            probabilities=[0.92, 0.02, 0.02, 0.02, 0.02],  # extreme skew
            option_count=5,
            question_num=2,
            question_title="体验2",
            dimension="体验",
        ),
        QuestionEntry(
            question_type="dropdown",
            probabilities=[0.0, 0.0, 1.0, 1.0, 1.0],
            option_count=5,
            question_num=3,
            question_title="体验3",
            dimension="体验",
        ),
        QuestionEntry(
            question_type="scale",
            probabilities=[0.0, 1.0, 1.0, 1.0, 0.0],
            option_count=5,
            question_num=4,
            question_title="意愿1",
            dimension="意愿",
        ),
        QuestionEntry(
            question_type="matrix",
            probabilities=[[0.0, 1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0, 0.0]],
            option_count=5,
            rows=2,
            question_num=5,
            question_title="意愿矩阵",
            dimension="意愿",
        ),
    ]
    infos_raw = [
        {
            "num": 1,
            "title": "体验1",
            "provider": "qq",
            "type_code": "3",
            "options": 5,
            "option_texts": ["非常不同意", "不同意", "一般", "同意", "非常同意"],
        },
        {
            "num": 2,
            "title": "体验2",
            "provider": "qq",
            "type_code": "3",
            "options": 5,
            "option_texts": ["非常不同意", "不同意", "一般", "同意", "非常同意"],
        },
        {
            "num": 3,
            "title": "体验3",
            "provider": "qq",
            "type_code": "7",
            "options": 5,
            "option_texts": ["1", "2", "3", "4", "5"],
        },
        {
            "num": 4,
            "title": "意愿1",
            "provider": "qq",
            "type_code": "5",
            "options": 5,
            "option_texts": ["1", "2", "3", "4", "5"],
        },
        {
            "num": 5,
            "title": "意愿矩阵",
            "provider": "qq",
            "type_code": "6",
            "options": 5,
            "rows": 2,
            "row_texts": ["意愿2", "意愿3"],
            "option_texts": ["1", "2", "3", "4", "5"],
        },
    ]
    sem_cfg = SemConfig(
        enabled=True,
        paradigm=PARADIGM_PLS_SEM,
        reverse_question_nums=[2],
        paths=[StructuralPathSpec("体验", "意愿", 0.45)],
    )
    n_samples = 80
    sim = simulate_sem_dataset(entries, infos_raw, sem_cfg, sample_count=n_samples, seed=98765)
    sem_cfg.locked_seed = sim.seed
    sem_cfg.locked_sample_count = n_samples
    sem_cfg.locked_signature = sim.signature

    runtime_cfg = RuntimeConfig(
        url="https://wj.qq.com/s2/demo",
        survey_title="零偏差保真测试",
        survey_provider="qq",
        target=n_samples,
        threads=1,
        reliability_mode_enabled=True,
        dimension_groups=["体验", "意愿"],
        sem_config=sem_cfg.to_dict(),
        question_entries=entries,
        questions_info=infos_raw,
    )
    with patch(
        "software.core.engine.runtime_preparation.build_enabled_reverse_fill_spec",
        return_value=None,
    ):
        exec_cfg = prepare_execution_artifacts(runtime_cfg).execution_config_template

    state = ExecutionState(config=exec_cfg)
    metas = ensure_survey_question_metas(infos_raw)
    cfg_idx_map = exec_cfg.question_config_index_map

    async def _collect_all() -> np.ndarray:
        collected = np.zeros((n_samples, len(sim.item_specs)), dtype=np.int64)
        for sample_i in range(n_samples):
            thread = f"Worker-{sample_i}"
            reserved = state.reserve_joint_sample(n_samples, thread)
            assert reserved == sample_i
            try:
                with provider_run_context(exec_cfg, state=state, thread_name=thread) as plan:
                    a1 = await build_choice_action(
                        None,
                        metas[0],
                        cfg_idx_map[1][1],
                        state,
                        provider="qq",
                        entry_type="single",
                        psycho_plan=plan,
                        thread_name=thread,
                        allow_ai_placeholder=False,
                    )
                    a2 = await build_choice_action(
                        None,
                        metas[1],
                        cfg_idx_map[2][1],
                        state,
                        provider="qq",
                        entry_type="single",
                        psycho_plan=plan,
                        thread_name=thread,
                        allow_ai_placeholder=False,
                    )
                    a3 = await build_choice_action(
                        None,
                        metas[2],
                        cfg_idx_map[3][1],
                        state,
                        provider="qq",
                        entry_type="dropdown",
                        psycho_plan=plan,
                        thread_name=thread,
                        allow_ai_placeholder=False,
                    )
                    a4 = build_score_action(
                        metas[3],
                        cfg_idx_map[4][1],
                        state,
                        option_count=5,
                        psycho_plan=plan,
                        answer_type="scale",
                    )
                    a5 = build_matrix_action(
                        metas[4],
                        cfg_idx_map[5][1],
                        state,
                        option_count=5,
                        question_id="q5",
                        psycho_plan=plan,
                    )
                    assert a1 is not None and a2 is not None and a3 is not None
                    collected[sample_i, 0] = a1.selected_indices[0]
                    collected[sample_i, 1] = a2.selected_indices[0]
                    collected[sample_i, 2] = a3.selected_indices[0]
                    collected[sample_i, 3] = a4.selected_indices[0]
                    collected[sample_i, 4] = a5.matrix_indices[0]
                    collected[sample_i, 5] = a5.matrix_indices[1]
            finally:
                state.commit_joint_sample(thread)
        return collected

    submitted_choices = asyncio.run(_collect_all())
    assert np.array_equal(submitted_choices, sim.raw_choice_indices)

    # Re-evaluate collected answers (converting back to positive scored matrix) and verify exact match
    re_scored = np.zeros_like(sim.scored_matrix)
    for col, spec in enumerate(sim.item_specs):
        for r_i in range(n_samples):
            raw_choice = int(submitted_choices[r_i, col])
            score_idx = (
                spec.score_by_choice_index[raw_choice]
                if spec.score_by_choice_index
                else raw_choice
            )
            re_scored[r_i, col] = float(
                (spec.option_count - score_idx) if spec.is_reversed else (score_idx + 1)
            )
    re_report = evaluate_sem_diagnostics(
        re_scored, sim.item_specs, sem_cfg, include_cb_fit=False, bootstrap_reps=0
    )
    assert re_report.htmt_max == pytest.approx(sim.report.htmt_max, abs=1e-12)
    for orig_d, re_d in zip(sim.report.dimension_results, re_report.dimension_results, strict=True):
        assert re_d.cronbach_alpha == pytest.approx(orig_d.cronbach_alpha, abs=1e-12)
        assert re_d.cr == pytest.approx(orig_d.cr, abs=1e-12)
        assert re_d.ave == pytest.approx(orig_d.ave, abs=1e-12)


def test_mixed_4_6_7_point_scales_pass_pls_sem_diagnostics() -> None:
    """Ensure 4-point, 6-point, and 7-point dimensions coexist cleanly in one SEM simulation."""
    scale_defs = [
        ("投入度", 4, ["从不", "很少", "有时", "经常"]),
        ("满意度", 6, ["非常不满意", "比较不满意", "有点不满意", "有点满意", "比较满意", "非常满意"]),
        ("持续意愿", 7, ["非常不同意", "比较不同意", "有点不同意", "中立", "有点同意", "比较同意", "非常同意"]),
    ]
    entries: list[QuestionEntry] = []
    infos: list[dict[str, object]] = []
    q = 1
    for dim, k_pts, labels in scale_defs:
        for i in range(4):
            entries.append(
                QuestionEntry(
                    question_type="single",
                    probabilities=[1.0] * k_pts,
                    option_count=k_pts,
                    question_num=q,
                    question_title=f"{dim}-题{i + 1}",
                    dimension=dim,
                )
            )
            infos.append(
                {
                    "num": q,
                    "title": f"{dim}-题{i + 1}",
                    "provider": "qq",
                    "type_code": "3",
                    "options": k_pts,
                    "option_texts": list(labels),
                }
            )
            q += 1

    cfg = SemConfig(
        enabled=True,
        paradigm=PARADIGM_PLS_SEM,
        paths=[
            StructuralPathSpec("投入度", "满意度", 0.42),
            StructuralPathSpec("满意度", "持续意愿", 0.45),
        ],
    )
    res = simulate_sem_dataset(entries, infos, cfg, sample_count=240)
    assert res.report.overall_passed
    # Verify value ranges respect each dimension's exact point count (4, 6, 7)
    assert int(res.raw_likert_matrix[:, 0:4].min()) >= 1
    assert int(res.raw_likert_matrix[:, 0:4].max()) <= 4
    assert int(res.raw_likert_matrix[:, 4:8].max()) <= 6
    assert int(res.raw_likert_matrix[:, 8:12].max()) <= 7
    assert int(res.raw_likert_matrix[:, 8:12].max()) >= 6

