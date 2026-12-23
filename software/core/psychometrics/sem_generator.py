from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm
from surveycore.core.psychometrics.joint_optimizer import (
    JOINT_PSYCHOMETRIC_SUPPORTED_TYPES,
    JointPsychometricAnswerPlan,
    JointPsychometricDimensionDiagnostic,
    build_psychometric_choice_key,
)
from surveycore.core.psychometrics.psychometric import PsychometricItem

from software.core.psychometrics.ordinal import (
    extract_option_texts,
    infer_enhanced_ordinal_option_mapping,
)
from software.core.psychometrics.sem_diagnostics import (
    SemDiagnosticReport,
    SemItemSpec,
    evaluate_sem_diagnostics,
)
from software.core.psychometrics.sem_spec import (
    PARADIGM_CB_SEM,
    SemConfig,
    compute_sem_signature,
    topological_sort_dimensions,
)


@dataclass(frozen=True)
class SemSimulationResult:
    seed: int
    sample_count: int
    signature: str
    item_specs: tuple[SemItemSpec, ...]
    raw_choice_indices: NDArray[np.int64]
    scored_matrix: NDArray[np.float64]
    raw_likert_matrix: NDArray[np.int64]
    report: SemDiagnosticReport

    def to_joint_plan(self) -> JointPsychometricAnswerPlan:
        answers_by_sample: dict[int, dict[str, int]] = {
            sample_idx: {} for sample_idx in range(self.sample_count)
        }
        item_dimension_map: dict[str, str] = {}
        runtime_items: list[PsychometricItem] = []

        for col_idx, spec in enumerate(self.item_specs):
            item_dimension_map[spec.choice_key] = spec.dimension
            runtime_items.append(
                PsychometricItem(
                    kind="matrix_row" if spec.row_index is not None else spec.question_type,
                    question_index=spec.question_num,
                    row_index=spec.row_index,
                    option_count=spec.option_count,
                    bias="center",
                    target_probabilities=[1.0 / spec.option_count] * spec.option_count,
                    score_by_choice_index=list(spec.score_by_choice_index)
                    if spec.score_by_choice_index
                    else None,
                )
            )
            col_choices = self.raw_choice_indices[:, col_idx]
            for sample_idx in range(self.sample_count):
                answers_by_sample[sample_idx][spec.choice_key] = int(col_choices[sample_idx])

        diagnostics_by_dimension: dict[str, JointPsychometricDimensionDiagnostic] = {}
        for dim_diag in self.report.dimension_results:
            diagnostics_by_dimension[dim_diag.dimension] = JointPsychometricDimensionDiagnostic(
                dimension=dim_diag.dimension,
                item_count=dim_diag.item_count,
                sample_count=self.sample_count,
                target_alpha=dim_diag.cronbach_alpha,
                actual_alpha=dim_diag.cronbach_alpha,
                max_alpha=dim_diag.cronbach_alpha,
                alpha_defined=dim_diag.item_count >= 2,
                degraded_for_ratio=False,
                reason="; ".join(dim_diag.issues) if dim_diag.issues else "SEM 目标区间联合生成",
            )

        return JointPsychometricAnswerPlan(
            answers_by_sample=answers_by_sample,
            diagnostics_by_dimension=diagnostics_by_dimension,
            item_dimension_map=item_dimension_map,
            items=runtime_items,
            sample_count=self.sample_count,
        )


def build_sem_item_specs(
    entries: Sequence[Any],
    questions_info: Sequence[Any] | None,
    sem_config: SemConfig,
) -> list[SemItemSpec]:
    info_map: dict[int, Any] = {}
    for item in questions_info or ():
        raw_num = item.get("num") if isinstance(item, Mapping) else getattr(item, "num", 0)
        try:
            q_num = int(raw_num or 0)
        except (TypeError, ValueError):
            q_num = 0
        if q_num > 0:
            info_map[q_num] = item

    reverse_set = set(sem_config.reverse_question_nums)
    specs: list[SemItemSpec] = []
    for index, entry in enumerate(entries, start=1):
        dim = str(getattr(entry, "dimension", "") or "").strip()
        if not dim:
            continue
        q_type = str(getattr(entry, "question_type", "") or "").strip().lower()
        if q_type not in JOINT_PSYCHOMETRIC_SUPPORTED_TYPES:
            continue
        if getattr(entry, "ai_enabled", False):
            continue

        q_num = int(getattr(entry, "question_num", None) or index)
        info = info_map.get(q_num)
        option_texts = extract_option_texts(entry, info)
        meta_opts = 0
        meta_rows = 0
        row_texts: list[str] = []
        if info is not None:
            raw_opts = (
                info.get("options") if isinstance(info, Mapping) else getattr(info, "options", 0)
            )
            raw_rows = info.get("rows") if isinstance(info, Mapping) else getattr(info, "rows", 0)
            raw_rtexts = (
                info.get("row_texts")
                if isinstance(info, Mapping)
                else getattr(info, "row_texts", [])
            )
            try:
                meta_opts = int(raw_opts or 0)
            except (TypeError, ValueError):
                meta_opts = 0
            try:
                meta_rows = int(raw_rows or 0)
            except (TypeError, ValueError):
                meta_rows = 0
            if isinstance(raw_rtexts, (list, tuple)):
                row_texts = [str(x or "").strip() for x in raw_rtexts]

        option_count = max(
            int(getattr(entry, "option_count", 0) or 0),
            meta_opts,
            len(option_texts),
        )
        if option_count < 2:
            option_count = 5

        score_map: tuple[int, ...] | None = None
        if q_type == "single":
            mapping = infer_enhanced_ordinal_option_mapping(option_texts)
            if mapping is not None and mapping.option_count == option_count:
                score_map = tuple(mapping.score_by_choice_index)
            else:
                score_map = tuple(range(option_count))

        is_rev = q_num in reverse_set
        if q_type == "matrix":
            row_count = max(1, int(getattr(entry, "rows", 0) or 0), meta_rows, len(row_texts))
            specs.extend(
                SemItemSpec(
                    choice_key=build_psychometric_choice_key(q_num, r_idx),
                    question_num=q_num,
                    question_type=q_type,
                    dimension=dim,
                    option_count=option_count,
                    row_index=r_idx,
                    score_by_choice_index=None,
                    is_reversed=is_rev,
                    label=f"Q{q_num}_R{r_idx + 1}",
                )
                for r_idx in range(row_count)
            )
        else:
            specs.append(
                SemItemSpec(
                    choice_key=build_psychometric_choice_key(q_num, None),
                    question_num=q_num,
                    question_type=q_type,
                    dimension=dim,
                    option_count=option_count,
                    row_index=None,
                    score_by_choice_index=score_map,
                    is_reversed=is_rev,
                    label=f"Q{q_num}",
                )
            )
    return specs


def _empirical_whiten(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Whiten an N x P matrix so sample means=0 and sample correlation=I (SimData @mvn)."""
    n, p = mat.shape
    centered = mat - np.mean(mat, axis=0, keepdims=True)
    if n <= p + 1:
        stds = np.std(centered, axis=0, ddof=1, keepdims=True)
        return np.where(stds > 1e-12, centered / np.where(stds > 1e-12, stds, 1.0), 0.0)
    cov = (centered.T @ centered) / float(n - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = np.where(eigvals > 1e-10, 1.0 / np.sqrt(np.maximum(eigvals, 1e-10)), 0.0)
    whitener = eigvecs @ np.diag(inv_sqrt) @ eigvecs.T
    return centered @ whitener


def _empirical_mvn(
    rng: np.random.Generator,
    sample_count: int,
    target_corr: NDArray[np.float64],
    *,
    empirical_blend: float = 0.85,
) -> NDArray[np.float64]:
    """Generate MVN blending exact empirical correlation (SimData @mvn) with natural sampling noise."""
    p = target_corr.shape[0]
    raw = rng.standard_normal((sample_count, p))
    eigvals, eigvecs = np.linalg.eigh(target_corr)
    eigvals_clipped = np.maximum(eigvals, 1e-6)
    psd_corr = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
    d_inv = 1.0 / np.sqrt(np.diag(psd_corr))
    psd_corr = psd_corr * np.outer(d_inv, d_inv)
    np.fill_diagonal(psd_corr, 1.0)
    chol = np.linalg.cholesky(psd_corr)

    exact = _empirical_whiten(raw) @ chol.T
    if empirical_blend >= 0.999 or sample_count <= p + 1:
        return exact
    noisy = raw @ chol.T
    blend = float(np.clip(empirical_blend, 0.0, 1.0))
    mixed = blend * exact + math.sqrt(max(0.0, 1.0 - blend**2)) * noisy
    means = np.mean(mixed, axis=0, keepdims=True)
    stds = np.std(mixed, axis=0, ddof=1, keepdims=True)
    return (mixed - means) / np.where(stds > 1e-12, stds, 1.0)


def _compute_ram_standardized_corr(
    a_mat: NDArray[np.float64], s_exo: NDArray[np.float64], topo_order: Sequence[int]
) -> NDArray[np.float64]:
    """SimData @ast + RAM closed-form implied correlation matrix (I - A)^-1 S (I - A)^-T."""
    p = a_mat.shape[0]
    s_mat = np.array(s_exo, dtype=np.float64, copy=True)
    eye = np.eye(p, dtype=np.float64)

    for node in topo_order:
        parents = np.flatnonzero(np.abs(a_mat[node]) > 1e-12)
        if parents.size == 0:
            continue
        inv_ia = np.linalg.inv(eye - a_mat)
        # Current implied variance of node with residual variance temporarily set to 0
        s_mat[node, node] = 0.0
        vcv_partial = inv_ia @ s_mat @ inv_ia.T
        explained = float(vcv_partial[node, node])
        if explained > 0.85:
            scale = math.sqrt(0.85 / explained)
            a_mat[node, :] *= scale
            explained = 0.85
        s_mat[node, node] = max(0.15, 1.0 - explained)

    inv_ia = np.linalg.inv(eye - a_mat)
    vcv = inv_ia @ s_mat @ inv_ia.T
    d_inv = 1.0 / np.sqrt(np.maximum(1e-9, np.diag(vcv)))
    corr = vcv * np.outer(d_inv, d_inv)
    corr = np.clip(corr, -0.995, 0.995)
    np.fill_diagonal(corr, 1.0)
    return corr


def _solve_target_loading_bounds(
    dim_ranges: dict[str, tuple[float, float]],
    k_items: int,
    is_cb: bool,
    option_count: int = 5,
) -> tuple[float, float]:
    """Invert midpoint of [alpha, cr, ave, loading] intervals into a continuous item loading band."""
    a_mid = 0.5 * sum(dim_ranges["alpha"])
    cr_mid = 0.5 * sum(dim_ranges["cr"])
    ave_mid = 0.5 * sum(dim_ranges["ave"])
    lam_lo_cfg, lam_hi_cfg = dim_ranges["loading"]
    lam_mid = 0.5 * (lam_lo_cfg + lam_hi_cfg)

    # Scale-point-adaptive discretization attenuation compensation (4pt loses more, 7+pt loses less)
    k_pts = max(2, int(option_count or 5))
    k_delta = 0.018 if k_pts <= 4 else (0.0 if k_pts == 5 else (-0.010 if k_pts == 6 else -0.018))
    disc_comp = (0.075 if is_cb else 0.045) + k_delta
    candidates: list[float] = [
        lam_mid + (0.045 if is_cb else 0.015) + 0.5 * k_delta,
        math.sqrt(max(0.25, ave_mid)) + (0.055 if is_cb else 0.025) + 0.5 * k_delta,
    ]

    if k_items >= 2:
        rho_a = a_mid / max(1e-6, k_items - a_mid * (k_items - 1.0))
        candidates.append(math.sqrt(max(0.20, min(0.94, rho_a))) + disc_comp)
        rho_cr = cr_mid / max(1e-6, k_items - cr_mid * (k_items - 1.0))
        candidates.append(math.sqrt(max(0.20, min(0.94, rho_cr))) + (0.045 if is_cb else 0.015))

    center = float(np.median(candidates))
    center = max(0.58, min(0.92, center))
    spread = 0.028
    return max(0.55, center - spread), min(0.93, center + spread)


def _sinh_arcsinh_likert_column(
    rng: np.random.Generator,
    sample_count: int,
    option_count: int,
    target_mean: float,
    target_sd: float,
    delta: float = 0.96,
) -> NDArray[np.int64]:
    """Generate sorted discrete 1..K Likert draws with controlled mean/SD via Sinh-Arcsinh + Probit."""
    k = max(2, int(option_count))
    mid = (k + 1) / 2.0
    # Mild skewness toward target mean (Jones-Pewsey Sinh-Arcsinh, inspired by SimData @sad)
    epsilon = float(np.clip((mid - target_mean) / max(1.0, float(k)) * 0.65, -0.35, 0.35))
    z_raw = rng.standard_normal(sample_count)
    z_sas = np.sinh(delta * np.arcsinh(z_raw) - epsilon)
    z_sas = (z_sas - float(np.mean(z_sas))) / max(1e-8, float(np.std(z_sas, ddof=1)))

    sd = max(0.35, float(target_sd))
    boundaries = np.arange(1.5, k, 1.0, dtype=np.float64)
    cutpoints = np.clip((boundaries - float(target_mean)) / sd, float(norm.ppf(0.015)), float(norm.ppf(0.985)))
    vals = np.digitize(z_sas, cutpoints).astype(np.int64)
    if int(np.min(vals)) == int(np.max(vals)) and sample_count >= 2:
        vals[int(np.argmax(z_sas))] = min(k - 1, int(vals[int(np.argmax(z_sas))]) + 1)
        vals[int(np.argmin(z_sas))] = max(0, int(vals[int(np.argmin(z_sas))]) - 1)
    vals.sort()
    return vals


def _rank_preserving_likert_discretize(
    continuous_items: NDArray[np.float64],
    target_item_corr: NDArray[np.float64],
    item_specs: Sequence[SemItemSpec],
    sem_config: SemConfig,
    rng: np.random.Generator,
    *,
    column_refine_steps: int = 4,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    """SimData @sadr inspired rank-preserving Likert discretization minimizing correlation error."""
    n, p = continuous_items.shape
    ranks_list = [np.argsort(np.argsort(continuous_items[:, j])) for j in range(p)]

    # Initial rank-preserving discrete matrix
    work = np.empty((n, p), dtype=np.float64)
    pos_zero = np.empty((n, p), dtype=np.int64)
    for j, spec in enumerate(item_specs):
        t_mean, t_sd = sem_config.resolve_target_mean_sd(spec.dimension, spec.option_count)
        sorted_vals = _sinh_arcsinh_likert_column(rng, n, spec.option_count, t_mean, t_sd)
        col_zero = sorted_vals[ranks_list[j]]
        pos_zero[:, j] = col_zero
        work[:, j] = (col_zero + 1).astype(np.float64)

    # Coordinate refinement: for each item, try a few Sinh-Arcsinh discrete draws and keep best corr fit
    if column_refine_steps > 1 and n >= 12 and p >= 2:
        z_work = (work - np.mean(work, axis=0, keepdims=True)) / np.maximum(
            1e-8, np.std(work, axis=0, ddof=1, keepdims=True)
        )
        for j, spec in enumerate(item_specs):
            t_mean, t_sd = sem_config.resolve_target_mean_sd(spec.dimension, spec.option_count)
            target_col_r = target_item_corr[:, j]
            cur_r = (z_work.T @ z_work[:, j]) / float(n - 1)
            best_err = float(np.sum(np.abs(cur_r - target_col_r)))
            best_zero = pos_zero[:, j]
            best_z = z_work[:, j]
            for _ in range(column_refine_steps - 1):
                delta_try = float(rng.uniform(0.88, 1.06))
                cand_sorted = _sinh_arcsinh_likert_column(
                    rng, n, spec.option_count, t_mean, t_sd, delta=delta_try
                )
                cand_zero = cand_sorted[ranks_list[j]]
                cand_f = (cand_zero + 1).astype(np.float64)
                std_c = float(np.std(cand_f, ddof=1))
                if std_c <= 1e-8:
                    continue
                cand_z = (cand_f - float(np.mean(cand_f))) / std_c
                cand_r = (z_work.T @ cand_z) / float(n - 1)
                cand_r[j] = 1.0
                err = float(np.sum(np.abs(cand_r - target_col_r)))
                if err < best_err:
                    best_err = err
                    best_zero = cand_zero
                    best_z = cand_z
            pos_zero[:, j] = best_zero
            work[:, j] = (best_zero + 1).astype(np.float64)
            z_work[:, j] = best_z

    raw_likert = np.empty((n, p), dtype=np.int64)
    raw_choice = np.empty((n, p), dtype=np.int64)
    for j, spec in enumerate(item_specs):
        col_pos = pos_zero[:, j]
        col_raw = (spec.option_count - 1 - col_pos) if spec.is_reversed else col_pos
        raw_likert[:, j] = col_raw + 1
        lookup = np.array(
            [spec.choice_index_for_score(s) for s in range(spec.option_count)], dtype=np.int64
        )
        raw_choice[:, j] = lookup[col_raw]

    return raw_choice, work, raw_likert


def _generate_single_candidate(
    item_specs: Sequence[SemItemSpec],
    sem_config: SemConfig,
    sample_count: int,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    rng = np.random.default_rng(seed)
    dims_in_order = list(dict.fromkeys(spec.dimension for spec in item_specs))
    ordered_dims, has_cycle, _ = topological_sort_dimensions(
        dims_in_order, sem_config.paths, sem_config.moderations
    )
    m = len(ordered_dims)
    p_total = len(item_specs)
    dim_to_idx = {d: i for i, d in enumerate(ordered_dims)}
    is_cb = sem_config.paradigm == PARADIGM_CB_SEM
    global_ranges = sem_config.effective_ranges()

    active_paths = [
        p
        for p in sem_config.paths
        if p.enabled and p.source in dim_to_idx and p.target in dim_to_idx
    ]
    active_mods = [
        mod
        for mod in sem_config.moderations
        if mod.enabled
        and mod.predictor in dim_to_idx
        and mod.moderator in dim_to_idx
        and mod.outcome in dim_to_idx
    ]

    # Pre-compute item loadings from target interval midpoints
    dim_item_counts: dict[str, int] = {}
    for spec in item_specs:
        dim_item_counts[spec.dimension] = dim_item_counts.get(spec.dimension, 0) + 1
    item_loadings = np.empty(p_total, dtype=np.float64)
    for col_idx, spec in enumerate(item_specs):
        d_ranges = sem_config.effective_ranges(spec.dimension)
        lo_l, hi_l = _solve_target_loading_bounds(
            d_ranges, dim_item_counts[spec.dimension], is_cb, option_count=spec.option_count
        )
        item_loadings[col_idx] = float(rng.uniform(lo_l, hi_l))

    # Build latent RAM matrices A_lat (m x m) & S_exo (m x m)
    a_lat = np.zeros((m, m), dtype=np.float64)
    attenuation = 1.07 if is_cb else 1.12
    if not has_cycle:
        for path in active_paths:
            a_lat[dim_to_idx[path.target], dim_to_idx[path.source]] = float(
                np.clip(path.beta * attenuation, -0.88, 0.88)
            )

    exo_lo, exo_hi = global_ranges["exo_corr"]
    exo_mid = 0.5 * (exo_lo + exo_hi)
    s_exo = np.eye(m, dtype=np.float64)
    exogenous_indices = [
        i
        for i in range(m)
        if np.all(np.abs(a_lat[i]) < 1e-12)
        and not any(dim_to_idx[mod.outcome] == i for mod in active_mods)
    ]
    if len(exogenous_indices) > 1 and exo_mid > 0.01:
        for ii in range(len(exogenous_indices)):
            for jj in range(ii + 1, len(exogenous_indices)):
                u, v = exogenous_indices[ii], exogenous_indices[jj]
                r_uv = float(rng.uniform(max(0.0, exo_lo), min(0.38, exo_hi)))
                s_exo[u, v] = r_uv
                s_exo[v, u] = r_uv

    # Empirical blend:
    # - PLS-SEM benefits from whitened empirical structure so paths & outer weights track targets tightly.
    # - CB-SEM keeps natural finite-sample Gaussian sampling (emp_blend=0) so ML-CFA chi2/df & RMSEA
    #   land naturally inside the target interval (e.g. chi2/df ~ 1.1-1.9) instead of shrinking below 0.8.
    emp_blend = 0.0 if is_cb else 0.85

    if not active_mods:
        # Pure RAM closed-form for full (latent + items) system -> exact empirical MVN!
        total_nodes = m + p_total
        a_full = np.zeros((total_nodes, total_nodes), dtype=np.float64)
        a_full[:m, :m] = a_lat
        s_full = np.eye(total_nodes, dtype=np.float64)
        s_full[:m, :m] = s_exo
        for col_idx, spec in enumerate(item_specs):
            a_full[m + col_idx, dim_to_idx[spec.dimension]] = item_loadings[col_idx]
        topo_full = list(range(total_nodes))
        implied_full = _compute_ram_standardized_corr(a_full, s_full, topo_full)
        target_item_corr = implied_full[m:, m:]
        full_cont = _empirical_mvn(rng, sample_count, implied_full, empirical_blend=emp_blend)
        continuous_items = full_cont[:, m:]
        if is_cb and (global_ranges["rmsea"][0] > 0.012 or global_ranges["chi2_df"][0] > 0.65):
            # Inject subtle cross-item minor disturbance so chi2/df does not collapse below lower bound
            rmsea_w = global_ranges["rmsea"][0] * 5.5
            chi2_w = 0.11 if global_ranges["chi2_df"][0] > 0.65 else 0.0
            minor_w = float(np.clip(max(rmsea_w, chi2_w), 0.06, 0.22))
            mf = rng.standard_normal((sample_count, max(1, m)))
            for col_idx in range(p_total):
                z_c = continuous_items[:, col_idx]
                continuous_items[:, col_idx] = (
                    math.sqrt(1.0 - minor_w**2) * z_c + minor_w * mf[:, col_idx % mf.shape[1]]
                )
    else:
        # Hybrid path: exact empirical MVN for exogenous + orthogonalized interaction moderation + RAM measurement
        incoming_paths_map: dict[int, list[Any]] = {i: [] for i in range(m)}
        incoming_mods_map: dict[int, list[Any]] = {i: [] for i in range(m)}
        for path in active_paths:
            incoming_paths_map[dim_to_idx[path.target]].append(path)
        for mod in active_mods:
            incoming_mods_map[dim_to_idx[mod.outcome]].append(mod)

        latent_mat = np.zeros((sample_count, m), dtype=np.float64)
        if exogenous_indices:
            exo_sub_corr = s_exo[np.ix_(exogenous_indices, exogenous_indices)]
            exo_draws = _empirical_mvn(rng, sample_count, exo_sub_corr, empirical_blend=0.95)
            for k_idx, node_idx in enumerate(exogenous_indices):
                latent_mat[:, node_idx] = exo_draws[:, k_idx]

        # Generate white noise residuals orthogonalized cleanly
        raw_eps = _empirical_whiten(rng.standard_normal((sample_count, m)))
        mod_boost = 1.24
        for node_idx in range(m):
            if node_idx in exogenous_indices:
                continue
            signal = np.zeros(sample_count, dtype=np.float64)
            main_cols: list[NDArray[np.float64]] = []
            for p_spec in incoming_paths_map[node_idx]:
                src_v = latent_mat[:, dim_to_idx[p_spec.source]]
                signal = signal + (p_spec.beta * attenuation) * src_v
                main_cols.append(src_v)
            for mod in incoming_mods_map[node_idx]:
                x_v = latent_mat[:, dim_to_idx[mod.predictor]]
                w_v = latent_mat[:, dim_to_idx[mod.moderator]]
                prod = x_v * w_v
                # Residualize interaction against (1, X, W) to prevent artificial VIF inflation
                proj_x = np.column_stack([np.ones(sample_count, dtype=np.float64), x_v, w_v])
                coef, *_ = np.linalg.lstsq(proj_x, prod, rcond=None)
                orth_prod = prod - proj_x @ coef
                orth_prod = orth_prod / max(1e-8, float(np.std(orth_prod, ddof=1)))
                signal = signal + (mod.beta * mod_boost) * orth_prod

            sig_var = float(np.var(signal, ddof=1))
            if sig_var > 0.84:
                signal = signal * math.sqrt(0.84 / sig_var)
                sig_var = 0.84
            eps = raw_eps[:, node_idx]
            # Orthogonalize disturbance against signal so realized R^2 matches target closely
            proj_sig = float(np.dot(eps, signal)) / max(1e-8, float(np.dot(signal, signal)))
            eps = eps - proj_sig * signal
            eps = (eps - float(np.mean(eps))) / max(1e-8, float(np.std(eps, ddof=1)))
            eta = signal + math.sqrt(max(0.16, 1.0 - sig_var)) * eps
            latent_mat[:, node_idx] = (eta - float(np.mean(eta))) / max(
                1e-8, float(np.std(eta, ddof=1))
            )

        # Measurement layer: CB-SEM uses independent Gaussian errors (+ tiny realistic shared noise
        # when target RMSEA > 0.025) so ML-CFA fit lands inside the target interval rather than chi2 < df.
        item_err_raw = (
            rng.standard_normal((sample_count, p_total))
            if is_cb
            else _empirical_whiten(rng.standard_normal((sample_count, p_total)))
        )
        continuous_items = np.empty((sample_count, p_total), dtype=np.float64)
        extra_minor_factor = (
            rng.standard_normal((sample_count, max(1, m))) if is_cb else None
        )
        rmsea_mid = 0.5 * sum(global_ranges["rmsea"]) if is_cb else 0.0
        minor_weight = float(np.clip((rmsea_mid - 0.015) * 3.2, 0.0, 0.16)) if is_cb else 0.0

        for col_idx, spec in enumerate(item_specs):
            eta = latent_mat[:, dim_to_idx[spec.dimension]]
            lam = item_loadings[col_idx]
            err = item_err_raw[:, col_idx]
            if not is_cb and emp_blend > 0.7:
                coef, *_ = np.linalg.lstsq(latent_mat, err, rcond=None)
                err_clean = err - latent_mat @ coef
                err_clean = err_clean / max(1e-8, float(np.std(err_clean, ddof=1)))
                err = emp_blend * err_clean + math.sqrt(max(0.0, 1.0 - emp_blend**2)) * err
            elif is_cb and extra_minor_factor is not None and minor_weight > 0.01:
                mf = extra_minor_factor[:, col_idx % extra_minor_factor.shape[1]]
                err = math.sqrt(1.0 - minor_weight**2) * err + minor_weight * mf
                err = err / max(1e-8, float(np.std(err, ddof=1)))
            continuous_items[:, col_idx] = lam * eta + math.sqrt(max(0.05, 1.0 - lam**2)) * err

        # Target item correlation matrix implied by realized latent correlations & loadings
        lat_corr = np.corrcoef(latent_mat, rowvar=False)
        if lat_corr.ndim == 0:
            lat_corr = np.ones((1, 1), dtype=np.float64)
        lam_mat = np.zeros((p_total, m), dtype=np.float64)
        for col_idx, spec in enumerate(item_specs):
            lam_mat[col_idx, dim_to_idx[spec.dimension]] = item_loadings[col_idx]
        target_item_corr = lam_mat @ lat_corr @ lam_mat.T
        np.fill_diagonal(target_item_corr, 1.0)

    return _rank_preserving_likert_discretize(
        continuous_items,
        target_item_corr,
        item_specs,
        sem_config,
        rng,
        column_refine_steps=0 if is_cb else 4,
    )


def simulate_sem_dataset(
    entries: Sequence[Any],
    questions_info: Sequence[Any] | None,
    sem_config: SemConfig | Mapping[str, Any],
    *,
    sample_count: int,
    seed: int | None = None,
    candidate_trials: int = 12,
    bootstrap_reps: int = 200,
) -> SemSimulationResult:
    cfg = sem_config if isinstance(sem_config, SemConfig) else SemConfig.from_dict(sem_config)
    n = max(1, int(sample_count or 1))
    item_specs = build_sem_item_specs(entries, questions_info, cfg)
    if not item_specs:
        raise ValueError("当前没有已分配维度的量表题，请先在「策略 → 维度分组」中将题目归入维度")

    dims_in_order = list(dict.fromkeys(spec.dimension for spec in item_specs))
    _, has_cycle, cycle_dims = topological_sort_dimensions(dims_in_order, cfg.paths, cfg.moderations)
    if has_cycle:
        raise ValueError(f"结构路径存在环路（涉及维度：{'、'.join(cycle_dims)}），请修正后再试算")

    signature = compute_sem_signature(cfg, entries, questions_info, n)
    if seed is not None:
        raw_choice, scored_mat, raw_likert = _generate_single_candidate(item_specs, cfg, n, seed)
        report = evaluate_sem_diagnostics(
            scored_mat,
            item_specs,
            cfg,
            include_cb_fit=True,
            include_efa=True,
            bootstrap_reps=bootstrap_reps,
        )
        return SemSimulationResult(
            seed=seed,
            sample_count=n,
            signature=signature,
            item_specs=tuple(item_specs),
            raw_choice_indices=raw_choice,
            scored_matrix=scored_mat,
            raw_likert_matrix=raw_likert,
            report=report,
        )

    trials = max(1, int(candidate_trials))
    base_rng = np.random.default_rng()
    candidate_seeds = [int(base_rng.integers(1, 2_000_000_000)) for _ in range(trials)]

    scored_candidates: list[
        tuple[float, int, NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]
    ] = []
    for cand_seed in candidate_seeds:
        raw_choice, scored_mat, raw_likert = _generate_single_candidate(
            item_specs, cfg, n, cand_seed
        )
        fast_report = evaluate_sem_diagnostics(
            scored_mat,
            item_specs,
            cfg,
            include_cb_fit=False,
            include_efa=False,
            bootstrap_reps=0,
        )
        scored_candidates.append(
            (fast_report.penalty_score, cand_seed, raw_choice, scored_mat, raw_likert)
        )
        if fast_report.overall_passed and cfg.paradigm != PARADIGM_CB_SEM and fast_report.penalty_score < 0.9:
            break

    scored_candidates.sort(key=lambda item: item[0])
    top_k = min(len(scored_candidates), 8 if cfg.paradigm == PARADIGM_CB_SEM else 2)

    best_result: SemSimulationResult | None = None
    for _, cand_seed, raw_choice, scored_mat, raw_likert in scored_candidates[:top_k]:
        full_report = evaluate_sem_diagnostics(
            scored_mat,
            item_specs,
            cfg,
            include_cb_fit=True,
            include_efa=True,
            bootstrap_reps=bootstrap_reps,
        )
        cand_result = SemSimulationResult(
            seed=cand_seed,
            sample_count=n,
            signature=signature,
            item_specs=tuple(item_specs),
            raw_choice_indices=raw_choice,
            scored_matrix=scored_mat,
            raw_likert_matrix=raw_likert,
            report=full_report,
        )
        if best_result is None or (
            (cand_result.report.overall_passed and not best_result.report.overall_passed)
            or (
                cand_result.report.overall_passed == best_result.report.overall_passed
                and cand_result.report.penalty_score < best_result.report.penalty_score
            )
        ):
            best_result = cand_result
        if cand_result.report.overall_passed and cand_result.report.penalty_score < 1.2:
            break

    assert best_result is not None
    return best_result


def export_sem_simulation_csv(result: SemSimulationResult, file_path: str | Path) -> Path:
    target = Path(file_path)
    headers = ["sample_id", *(spec.label or spec.choice_key for spec in result.item_specs)]
    with target.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for row_idx in range(result.sample_count):
            row = [row_idx + 1, *(int(v) for v in result.raw_likert_matrix[row_idx])]
            writer.writerow(row)
    return target


def export_sem_simulation_excel(result: SemSimulationResult, file_path: str | Path) -> Path:
    from openpyxl import Workbook

    target = Path(file_path)
    wb = Workbook()
    headers = ["sample_id", *(spec.label or spec.choice_key for spec in result.item_specs)]

    ws_data = wb.active
    assert ws_data is not None
    ws_data.title = "模拟数据"
    ws_data.append(headers)
    for row_idx in range(result.sample_count):
        ws_data.append([row_idx + 1, *(int(v) for v in result.raw_likert_matrix[row_idx])])

    ws_scored = wb.create_sheet("反向校正数据")
    ws_scored.append(headers)
    for row_idx in range(result.sample_count):
        ws_scored.append([row_idx + 1, *(round(float(v)) for v in result.scored_matrix[row_idx])])

    ws_diag = wb.create_sheet("信效度诊断")
    ws_diag.append(
        ["维度", "题数", "Cronbach α", "CR", "\u03c1A", "AVE", "最低载荷", "均值", "标准差", "是否达标"]
    )
    for d in result.report.dimension_results:
        ws_diag.append(
            [
                d.dimension,
                d.item_count,
                round(d.cronbach_alpha, 4),
                round(d.cr, 4),
                round(d.rho_a, 4),
                round(d.ave, 4),
                round(d.min_loading, 4),
                round(d.mean, 3),
                round(d.sd, 3),
                "达标" if d.passed else "; ".join(d.issues),
            ]
        )
    if result.report.path_results:
        ws_diag.append([])
        ws_diag.append(["路径", "目标 β", "模拟 β", "t 值", "p 值", "VIF", "f²", "是否达标"])
        for p_r in result.report.path_results:
            ws_diag.append(
                [
                    f"{p_r.source} -> {p_r.target}",
                    round(p_r.target_beta, 3),
                    round(p_r.estimated_beta, 4),
                    round(p_r.t_value, 3),
                    round(p_r.p_value, 4),
                    round(p_r.vif, 3),
                    round(p_r.f_squared, 4),
                    "达标" if p_r.passed else "未达标",
                ]
            )
    wb.save(target)
    return target


__all__ = [
    "SemSimulationResult",
    "build_sem_item_specs",
    "export_sem_simulation_csv",
    "export_sem_simulation_excel",
    "simulate_sem_dataset",
]
