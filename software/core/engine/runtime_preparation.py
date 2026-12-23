from __future__ import annotations

import copy
import logging
import threading
from collections import deque
from dataclasses import replace

from surveycore.core.psychometrics.psychometric import normalize_target_alpha
from surveycore.core.questions.config import (
    GLOBAL_RELIABILITY_DIMENSION,
    QuestionEntry,
    configure_probabilities,
    validate_question_config,
)
from surveycore.core.reverse_fill import ReverseFillSpec
from surveycore.providers.contracts import SurveyQuestionMeta
from surveycore.providers.errors import SurveyProviderStatusError
from surveycore.wjx.provider.parser import _extract_allow_weixin, _raise_wjx_page_state_errors

from software.core.config.answer_datetime_window import (
    answer_datetime_window_to_epoch_ms,
    normalize_answer_datetime_window,
    parse_answer_datetime_string,
)
from software.core.config.codec import clone_questions_info
from software.core.config.schema import DEFAULT_TARGET_ALPHA, RuntimeConfig
from software.core.engine.constants import HTTP_MAX_THREADS
from software.core.engine.execution_artifacts import (
    PreparedExecutionArtifacts,
    RuntimePreparationError,
)
from software.core.psychometrics.ordinal import (
    extract_option_texts,
    infer_enhanced_ordinal_option_mapping,
)
from software.core.psychometrics.sem_diagnostics import SemItemSpec
from software.core.psychometrics.sem_generator import (
    build_sem_item_specs,
    simulate_sem_dataset,
)
from software.core.psychometrics.sem_spec import (
    SemConfig,
    compute_sem_signature,
    find_rule_conflicts_with_sem,
)
from software.core.reverse_fill.intent import resolve_reverse_fill_intent
from software.core.reverse_fill.validation import build_enabled_reverse_fill_spec
from software.core.task import ExecutionConfig
from software.network.http.defaults import DEFAULT_HTTP_HEADERS
from software.network.proxy import set_proxy_occupy_minute_by_answer_duration
from software.providers.common import (
    SURVEY_PROVIDER_WJX,
    detect_survey_provider,
    make_provider_question_key,
    normalize_survey_provider,
    supports_answer_datetime_window,
)


def _check_cancelled(stop_signal: threading.Event | None) -> None:
    if stop_signal is not None and stop_signal.is_set():
        raise RuntimePreparationError("运行准备已取消")


def _validate_answer_datetime_window(config: RuntimeConfig, survey_provider: str) -> None:
    if not supports_answer_datetime_window(survey_provider):
        return
    start_text, end_text = normalize_answer_datetime_window(config.answer_datetime_window)
    if not start_text and not end_text:
        return
    if not start_text or not end_text:
        raise RuntimePreparationError("见数作答时间窗未配完整，请先设置开始和结束日期时间")
    start_dt, end_dt = (
        parse_answer_datetime_string(start_text),
        parse_answer_datetime_string(end_text),
    )
    if start_dt is None or end_dt is None:
        raise RuntimePreparationError("见数作答时间窗格式无效，请重新选择日期时间")
    if end_dt <= start_dt:
        raise RuntimePreparationError("见数结束日期时间必须晚于开始日期时间")
    if int((end_dt - start_dt).total_seconds()) < max(0, int(config.answer_duration[1])):
        raise RuntimePreparationError("见数作答时间窗太窄，容不下当前最长作答时长")


def _check_wjx_survey_page(
    config: RuntimeConfig, survey_provider: str, stop_signal: threading.Event | None = None
) -> bool | None:
    url = str(config.url or "").strip()
    if survey_provider != SURVEY_PROVIDER_WJX or not url or (stop_signal and stop_signal.is_set()):
        return None
    try:
        import software.network.http as http_client

        response = http_client.get(url, timeout=8, headers=DEFAULT_HTTP_HEADERS, proxies={})
        response.raise_for_status()
    except Exception:
        logging.info("启动前问卷星状态复查失败，已放行到运行时处理", exc_info=True)
        return None
    if stop_signal is not None and stop_signal.is_set():
        return None
    _raise_wjx_page_state_errors(response.text)
    return _extract_allow_weixin(response.text)


def _build_questions_metadata(
    questions_info: list[SurveyQuestionMeta],
) -> dict[int, SurveyQuestionMeta]:
    metadata: dict[int, SurveyQuestionMeta] = {}
    for item in questions_info:
        try:
            q_num = int(item.num or 0)
        except TypeError, ValueError, OverflowError:
            q_num = 0
        if q_num > 0:
            metadata[q_num] = item
    return metadata


def _build_provider_question_metadata(
    questions_info: list[SurveyQuestionMeta],
) -> dict[str, SurveyQuestionMeta]:
    metadata: dict[str, SurveyQuestionMeta] = {}
    for item in questions_info:
        key = make_provider_question_key(
            item.provider, item.provider_page_id, item.provider_question_id
        )
        if key and key not in metadata:
            metadata[key] = item
    return metadata


def _build_execution_config_template(
    config: RuntimeConfig,
    *,
    survey_title: str,
    survey_provider: str,
    weixin_only: bool,
    reverse_fill_spec: ReverseFillSpec | None,
    questions_info: list[SurveyQuestionMeta],
) -> ExecutionConfig:
    requested_target_num = max(1, int(config.target or 1))
    requested_num_threads = max(1, int(config.threads or 1))
    if reverse_fill_spec is not None:
        requested_target_num = max(1, int(reverse_fill_spec.target_num or 1))
        requested_num_threads = min(max(1, config.reverse_fill_threads), requested_target_num)
    max_submit_attempts = max(0, int(config.max_submit_attempts or 0))
    execution_config = ExecutionConfig(
        url=str(config.url or ""),
        survey_title=survey_title,
        survey_provider=survey_provider,
        target_num=requested_target_num,
        num_threads=max(1, min(HTTP_MAX_THREADS, requested_num_threads)),
        fail_threshold=min(5, max_submit_attempts) if max_submit_attempts > 0 else 5,
        max_submit_attempts=max_submit_attempts,
        submit_interval_range_seconds=(
            int(config.submit_interval[0]),
            int(config.submit_interval[1]),
        ),
        answer_duration_range_seconds=(
            int(config.answer_duration[0]),
            int(config.answer_duration[1]),
        ),
        answer_datetime_window_ms=answer_datetime_window_to_epoch_ms(config.answer_datetime_window),
        random_proxy_ip_enabled=bool(config.random_ip_enabled),
        proxy_source=str(config.proxy_source or "default").strip().lower(),
        proxy_ip_pool=deque(),
        random_user_agent_enabled=(
            config.weixin_random_ua_enabled if weixin_only else config.random_ua_enabled
        ),
        user_agent_ratios=dict(
            config.weixin_random_ua_ratios if weixin_only else config.random_ua_ratios
        ),
        pause_on_aliyun_captcha=bool(config.pause_on_aliyun_captcha),
        stop_on_fail_enabled=bool(config.fail_stop_enabled),
        answer_rules=copy.deepcopy(list(config.answer_rules or [])),
        reverse_fill_spec=copy.deepcopy(reverse_fill_spec),
        psycho_target_alpha=normalize_target_alpha(
            config.psycho_target_alpha, default=DEFAULT_TARGET_ALPHA
        ),
        ai_mode="provider",
        ai_system_prompt=str(config.ai_system_prompt or "").strip(),
    )
    execution_config.questions_metadata = _build_questions_metadata(questions_info)
    if reverse_fill_spec is not None:
        execution_config.reverse_fill_intent_by_question = {
            int(plan.question_num): resolve_reverse_fill_intent(plan).value
            for plan in reverse_fill_spec.question_plans
        }
    execution_config.provider_question_metadata_map = _build_provider_question_metadata(
        questions_info
    )
    return execution_config


def _hydrate_enhanced_single_psychometrics(
    entries: list[QuestionEntry],
    execution_config: ExecutionConfig,
    *,
    reliability_mode_enabled: bool,
) -> None:
    if not reliability_mode_enabled and not any(
        str(getattr(entry, "dimension", "") or "").strip() for entry in entries
    ):
        return

    ordinal_map = dict(getattr(execution_config, "question_ordinal_score_map", None) or {})
    dimension_map = dict(getattr(execution_config, "question_dimension_map", None) or {})
    bias_map = dict(getattr(execution_config, "question_psycho_bias_map", None) or {})
    questions_meta = getattr(execution_config, "questions_metadata", None) or {}
    config_index_map = getattr(execution_config, "question_config_index_map", None) or {}
    has_explicit_dimensions = any(
        bool(val) and val != GLOBAL_RELIABILITY_DIMENSION for val in dimension_map.values()
    ) or any(str(getattr(entry, "dimension", "") or "").strip() for entry in entries)

    hydrated_candidates: list[int] = []
    for index, entry in enumerate(entries, start=1):
        if str(getattr(entry, "question_type", "") or "").strip().lower() != "single":
            continue
        if getattr(entry, "ai_enabled", False):
            continue
        q_num = entry.question_num if entry.question_num is not None else index
        if q_num not in config_index_map:
            continue

        meta = questions_meta.get(q_num)
        option_texts = extract_option_texts(entry, meta)
        meta_count = int(getattr(meta, "options", 0) or 0) if meta is not None else 0
        option_count = max(int(getattr(entry, "option_count", 0) or 0), meta_count, len(option_texts))
        if option_count < 2:
            continue

        explicit_dim = str(getattr(entry, "dimension", "") or "").strip()
        if q_num not in ordinal_map:
            mapping = infer_enhanced_ordinal_option_mapping(option_texts)
            if mapping is not None and mapping.option_count == option_count:
                ordinal_map[q_num] = list(mapping.score_by_choice_index)
            elif explicit_dim:
                ordinal_map[q_num] = list(range(option_count))
            else:
                continue

        if explicit_dim:
            dimension_map[q_num] = explicit_dim
            has_explicit_dimensions = True
        elif reliability_mode_enabled:
            hydrated_candidates.append(q_num)
        bias_map.setdefault(q_num, str(getattr(entry, "psycho_bias", "custom") or "custom"))

    if reliability_mode_enabled and not has_explicit_dimensions:
        for q_num in hydrated_candidates:
            dimension_map.setdefault(q_num, GLOBAL_RELIABILITY_DIMENSION)

    execution_config.question_ordinal_score_map = ordinal_map
    execution_config.question_dimension_map = dimension_map
    execution_config.question_psycho_bias_map = bias_map


def _release_zero_weights_for_sem_items(
    execution_config: ExecutionConfig,
    item_specs: list[SemItemSpec],
) -> int:
    """Ensure zero-weight options on SEM-controlled items cannot rewrite locked SEM answers."""
    config_index_map = getattr(execution_config, "question_config_index_map", None) or {}
    dimension_map = dict(getattr(execution_config, "question_dimension_map", None) or {})
    released_count = 0

    for spec in item_specs:
        q_num = int(spec.question_num)
        dimension_map[q_num] = spec.dimension
        mapping = config_index_map.get(q_num)
        if not mapping:
            continue
        q_type, start_idx = mapping
        target_idx = int(start_idx) + (int(spec.row_index) if spec.row_index is not None else 0)
        opt_count = max(2, int(spec.option_count or 2))

        prob_attr = {
            "single": "single_prob",
            "dropdown": "droplist_prob",
            "scale": "scale_prob",
            "score": "scale_prob",
            "matrix": "matrix_prob",
        }.get(str(q_type or "").strip().lower())
        if not prob_attr:
            continue
        prob_list = getattr(execution_config, prob_attr, None)
        if not isinstance(prob_list, list) or not (0 <= target_idx < len(prob_list)):
            continue
        current = prob_list[target_idx]
        if isinstance(current, list) and any(float(w or 0.0) <= 0.0 for w in current):
            prob_list[target_idx] = [1.0 / opt_count] * opt_count
            released_count += 1

    execution_config.question_dimension_map = dimension_map
    return released_count


def _attach_sem_joint_plan_if_enabled(
    config: RuntimeConfig,
    runtime_question_entries: list[QuestionEntry],
    questions_info: list[SurveyQuestionMeta],
    execution_config: ExecutionConfig,
) -> None:
    if not bool(config.reliability_mode_enabled):
        return
    sem_cfg = SemConfig.from_dict(getattr(config, "sem_config", None))
    if not sem_cfg.enabled:
        return
    item_specs = build_sem_item_specs(runtime_question_entries, questions_info, sem_cfg)
    if not item_specs:
        logging.warning("已启用 SEM 信效度约束，但当前没有已归入维度的量表题，已跳过 SEM 联合计划")
        return

    if conflicts := find_rule_conflicts_with_sem(config.answer_rules, runtime_question_entries):
        conflict_text = "、".join(f"Q{num}" for num in conflicts)
        logging.warning(
            "检测到条件规则作用于已纳入 SEM 维度的题目（%s），条件规则可能覆盖部分答案并导致实际信效度偏离模拟结果",
            conflict_text,
        )

    sample_count = max(1, int(getattr(execution_config, "target_num", 1) or 1))
    current_sig = compute_sem_signature(
        sem_cfg, runtime_question_entries, questions_info, sample_count
    )
    use_locked_seed = (
        sem_cfg.locked_seed is not None
        and sem_cfg.locked_sample_count == sample_count
        and sem_cfg.locked_signature == current_sig
    )
    if sem_cfg.locked_seed is not None and not use_locked_seed:
        logging.info("SEM 锁定样本的配置或目标份数已变更，将按当前配置重新生成模拟样本")

    result = simulate_sem_dataset(
        runtime_question_entries,
        questions_info,
        sem_cfg,
        sample_count=sample_count,
        seed=sem_cfg.locked_seed if use_locked_seed else None,
        candidate_trials=12,
        bootstrap_reps=0,
    )
    execution_config.joint_psychometric_answer_plan = result.to_joint_plan()
    released = _release_zero_weights_for_sem_items(execution_config, item_specs)
    report = result.report
    logging.info(
        "已注入 SEM 样本计划 | paradigm=%s | locked=%s | N=%s | passed=%s | HTMT_max=%.3f | KMO=%.3f | released_zero_weights=%s",
        report.paradigm,
        use_locked_seed,
        sample_count,
        report.overall_passed,
        report.htmt_max,
        report.efa.kmo if report.efa.available else 0.0,
        released,
    )


def prepare_execution_artifacts(
    config: RuntimeConfig,
    *,
    fallback_survey_title: str = "",
    stop_signal: threading.Event | None = None,
) -> PreparedExecutionArtifacts:
    _check_cancelled(stop_signal)
    question_entries = list(config.question_entries or [])
    if not question_entries:
        raise RuntimePreparationError(
            "未配置任何题目，请先解析问卷或载入配置", log_message="未配置任何题目，无法启动"
        )
    survey_provider = normalize_survey_provider(
        config.survey_provider, default=detect_survey_provider(config.url) or SURVEY_PROVIDER_WJX
    )
    _validate_answer_datetime_window(config, survey_provider)
    try:
        allow_weixin = _check_wjx_survey_page(config, survey_provider, stop_signal)
    except (SurveyProviderStatusError, ValueError, OverflowError) as exc:
        raise RuntimePreparationError(
            str(exc), log_message=f"启动前问卷状态检查失败：{exc}"
        ) from exc
    _check_cancelled(stop_signal)
    if allow_weixin is None:
        allow_weixin = config.allow_weixin

    questions_info = clone_questions_info(
        config.questions_info or [], default_provider=survey_provider
    )
    questions_info_inputs: list[SurveyQuestionMeta | dict[str, object]] = list(questions_info)
    runtime_question_entries = [
        replace(entry, question_type="dropdown")
        if entry.question_type == "multilevel_dropdown"
        else entry
        for entry in question_entries
    ]
    if validation_error := validate_question_config(
        runtime_question_entries, questions_info_inputs
    ):
        raise RuntimePreparationError(
            f"题目配置存在冲突，无法启动：\n\n{validation_error}",
            log_message=f"题目配置验证失败：{validation_error}",
        )
    try:
        reverse_fill_spec = build_enabled_reverse_fill_spec(
            config,
            questions_info_inputs,
            question_entries,
            cancellation_check=stop_signal.is_set if stop_signal is not None else None,
        )
    except Exception as exc:
        raise RuntimePreparationError(
            str(exc), log_message=f"反填配置验证失败：{exc}", detailed=True
        ) from exc
    _check_cancelled(stop_signal)

    try:
        raw_dur = config.answer_duration or (0, 0)
        set_proxy_occupy_minute_by_answer_duration(
            (int(raw_dur[0]), int(raw_dur[1])), survey_provider=survey_provider
        )
    except Exception:
        logging.debug("同步随机IP占用时长失败", exc_info=True)

    execution_config = _build_execution_config_template(
        config,
        survey_title=str(config.survey_title or "") or str(fallback_survey_title or ""),
        survey_provider=survey_provider,
        weixin_only=survey_provider == SURVEY_PROVIDER_WJX and allow_weixin is True,
        reverse_fill_spec=reverse_fill_spec,
        questions_info=questions_info,
    )
    try:
        configure_probabilities(
            runtime_question_entries,
            ctx=execution_config,
            reliability_mode_enabled=bool(config.reliability_mode_enabled),
        )
        _hydrate_enhanced_single_psychometrics(
            runtime_question_entries,
            execution_config,
            reliability_mode_enabled=bool(config.reliability_mode_enabled),
        )
        _attach_sem_joint_plan_if_enabled(
            config,
            runtime_question_entries,
            questions_info,
            execution_config,
        )
    except Exception as exc:
        raise RuntimePreparationError(str(exc), log_message=f"配置题目失败：{exc}") from exc

    return PreparedExecutionArtifacts(
        execution_config_template=execution_config,
        survey_provider=survey_provider,
        question_entries=list(question_entries),
        questions_info=questions_info,
        reverse_fill_spec=reverse_fill_spec,
    )
