from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import chi2
from scipy.stats import t as student_t
from surveycore.core.psychometrics.validity import analyze_validity

from software.core.psychometrics.pls_solver import (
    estimate_two_stage_structural_ols,
    run_pls_sem_path_weighting,
)
from software.core.psychometrics.sem_spec import (
    PARADIGM_CB_SEM,
    SemConfig,
    detect_mediation_chains,
)


@dataclass(frozen=True)
class SemItemSpec:
    choice_key: str
    question_num: int
    question_type: str
    dimension: str
    option_count: int
    row_index: int | None = None
    score_by_choice_index: tuple[int, ...] | None = None
    is_reversed: bool = False
    label: str = ""

    def choice_index_for_score(self, score_index: int) -> int:
        clamped = max(0, min(self.option_count - 1, int(score_index)))
        if not self.score_by_choice_index:
            return clamped
        for idx, mapped in enumerate(self.score_by_choice_index):
            if mapped == clamped:
                return max(0, min(self.option_count - 1, idx))
        return clamped


@dataclass(frozen=True)
class DimensionDiagnostic:
    dimension: str
    item_count: int
    cronbach_alpha: float
    cr: float
    rho_a: float
    ave: float
    min_loading: float
    max_loading: float
    item_loadings: tuple[tuple[str, float], ...]
    mean: float
    sd: float
    passed: bool
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class PathDiagnostic:
    source: str
    target: str
    target_beta: float
    estimated_beta: float
    t_value: float
    p_value: float
    vif: float
    f_squared: float
    passed: bool


@dataclass(frozen=True)
class MediationDiagnostic:
    source: str
    mediator: str
    outcome: str
    path_a: float
    path_b: float
    indirect_effect: float
    direct_effect: float | None
    sobel_z: float
    sobel_p: float
    boot_ci_low: float
    boot_ci_high: float
    mediation_type: str
    passed: bool


@dataclass(frozen=True)
class ModerationDiagnostic:
    predictor: str
    moderator: str
    outcome: str
    target_beta: float
    estimated_beta: float
    t_value: float
    p_value: float
    passed: bool


@dataclass(frozen=True)
class EfaDiagnostic:
    available: bool
    kmo: float = 0.0
    bartlett_chi2: float = 0.0
    bartlett_df: int = 0
    bartlett_p: float = 1.0
    passed: bool = False
    note: str = ""


@dataclass(frozen=True)
class CbFitDiagnostic:
    available: bool
    chi2: float = 0.0
    df: int = 0
    chi2_df: float = 0.0
    cfi: float = 0.0
    tli: float = 0.0
    rmsea: float = 0.0
    srmr: float = 0.0
    converged: bool = False
    passed: bool = False
    note: str = ""


@dataclass(frozen=True)
class SemDiagnosticReport:
    sample_count: int
    paradigm: str
    dimensions_order: tuple[str, ...]
    dimension_results: tuple[DimensionDiagnostic, ...]
    fornell_larcker_matrix: tuple[tuple[float, ...], ...]
    fornell_larcker_passed: bool
    htmt_matrix: tuple[tuple[float, ...], ...]
    htmt_max: float
    htmt_passed: bool
    efa: EfaDiagnostic
    cb_fit: CbFitDiagnostic
    path_results: tuple[PathDiagnostic, ...]
    mediation_results: tuple[MediationDiagnostic, ...]
    moderation_results: tuple[ModerationDiagnostic, ...]
    r_squared_by_dimension: dict[str, float] = field(default_factory=dict)
    overall_passed: bool = False
    penalty_score: float = 0.0
    warnings: tuple[str, ...] = ()


def _safe_standardize_matrix(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    means = np.mean(mat, axis=0, keepdims=True)
    stds = np.std(mat, axis=0, ddof=1, keepdims=True)
    safe_stds = np.where(stds > 1e-12, stds, 1.0)
    return np.where(stds > 1e-12, (mat - means) / safe_stds, 0.0)


def _safe_corr_matrix(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    z = _safe_standardize_matrix(mat)
    n = max(2, mat.shape[0])
    corr = (z.T @ z) / float(n - 1)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _range_penalty(
    value: float, bounds: tuple[float, float], *, out_weight: float, mid_weight: float = 0.5
) -> tuple[bool, float]:
    lo, hi = bounds
    mid = 0.5 * (lo + hi)
    if value < lo:
        return False, out_weight * (lo - value) + mid_weight * (mid - value)
    if value > hi:
        return False, out_weight * (value - hi) + mid_weight * (value - mid)
    return True, mid_weight * abs(value - mid)


def _compute_efa(
    scored_matrix: NDArray[np.float64], n_factors: int, kmo_range: tuple[float, float]
) -> EfaDiagnostic:
    n, p = scored_matrix.shape
    lo_kmo, hi_kmo = kmo_range
    if p < 3 or n <= p:
        return EfaDiagnostic(
            available=False,
            note=f"样本量({n})须大于题项数({p})且至少 3 道题才可计算 KMO/Bartlett",
        )
    try:
        factors = max(1, min(n_factors, p - 1))
        if (p - factors) ** 2 >= p + factors:
            res = analyze_validity(scored_matrix, n_factors=factors)
            passed = (lo_kmo <= res.kmo <= hi_kmo) and res.bartlett_p < 0.05
            return EfaDiagnostic(
                available=True,
                kmo=res.kmo,
                bartlett_chi2=res.bartlett_chi2,
                bartlett_df=res.bartlett_df,
                bartlett_p=res.bartlett_p,
                passed=passed,
            )
    except Exception:
        pass

    corr = _safe_corr_matrix(scored_matrix)
    eigenvalues = np.linalg.eigvalsh(corr)
    if float(eigenvalues[0]) <= 1e-10:
        return EfaDiagnostic(available=False, note="题项相关矩阵接近奇异，无法计算 KMO/Bartlett")
    precision = np.linalg.inv(corr)
    inv_diag = 1.0 / np.diag(precision)
    partial_sq = (precision**2) * np.outer(inv_diag, inv_diag)
    corr_sq = corr**2
    np.fill_diagonal(partial_sq, 0.0)
    np.fill_diagonal(corr_sq, 0.0)
    r_sum = float(np.sum(corr_sq))
    denom = r_sum + float(np.sum(partial_sq))
    if denom <= 1e-12:
        return EfaDiagnostic(available=False, note="题目相关性过低，无法计算 KMO")
    kmo = r_sum / denom
    stat = float(-(n - 1.0 - (2.0 * p + 5.0) / 6.0) * float(np.sum(np.log(eigenvalues))))
    df = p * (p - 1) // 2
    p_val = float(chi2.sf(stat, df))
    return EfaDiagnostic(
        available=True,
        kmo=kmo,
        bartlett_chi2=stat,
        bartlett_df=df,
        bartlett_p=p_val,
        passed=(lo_kmo <= kmo <= hi_kmo and p_val < 0.05),
    )


def _build_unit_corr_from_params(m: int, raw_corr_params: NDArray[np.float64]) -> NDArray[np.float64]:
    if m <= 1:
        return np.ones((1, 1), dtype=np.float64)
    l_mat = np.zeros((m, m), dtype=np.float64)
    l_mat[0, 0] = 1.0
    pos = 0
    for i in range(1, m):
        row = np.empty(i + 1, dtype=np.float64)
        for j in range(i):
            row[j] = float(raw_corr_params[pos])
            pos += 1
        row[i] = 1.0
        norm = float(np.linalg.norm(row))
        l_mat[i, : i + 1] = row / max(norm, 1e-8)
    phi = l_mat @ l_mat.T
    np.fill_diagonal(phi, 1.0)
    return phi


def _fit_cb_cfa(
    corr: NDArray[np.float64],
    dim_item_indices: list[list[int]],
    init_loadings: NDArray[np.float64],
    sample_count: int,
    ranges: dict[str, tuple[float, float]],
) -> tuple[CbFitDiagnostic, NDArray[np.float64] | None]:
    p = corr.shape[0]
    m = len(dim_item_indices)
    if p < 3 or sample_count <= p:
        return (
            CbFitDiagnostic(
                available=False,
                note=f"样本量({sample_count})须大于题项数({p})且至少 3 题才可计算 CFA 拟合",
            ),
            None,
        )

    n_corr_params = m * (m - 1) // 2
    free_params = 2 * p + n_corr_params
    df = p * (p + 1) // 2 - free_params
    if df <= 0:
        return (
            CbFitDiagnostic(
                available=False, note=f"模型自由度不足(df={df})，建议每个维度至少包含 3 道量表题"
            ),
            None,
        )

    sign_s, logdet_s = np.linalg.slogdet(corr)
    if sign_s <= 0:
        return (
            CbFitDiagnostic(available=False, note="样本相关矩阵非正定，无法进行 ML-CFA 拟合"),
            None,
        )

    dim_of_item = np.zeros(p, dtype=np.int64)
    for d_idx, indices in enumerate(dim_item_indices):
        for col_idx in indices:
            dim_of_item[col_idx] = d_idx

    init_lam = np.clip(init_loadings, 0.30, 0.92)
    init_theta = np.clip(1.0 - init_lam**2, 0.05, 0.90)
    init_phi = np.zeros(n_corr_params, dtype=np.float64)
    x0 = np.concatenate([init_lam, init_theta, init_phi])
    bounds = [(0.15, 0.98)] * p + [(0.02, 1.50)] * p + [(-2.5, 2.5)] * n_corr_params

    def _implied_sigma(params: NDArray[np.float64]) -> NDArray[np.float64]:
        lam_vec = params[:p]
        theta_vec = params[p : 2 * p]
        phi = _build_unit_corr_from_params(m, params[2 * p :])
        lam_mat = np.zeros((p, m), dtype=np.float64)
        lam_mat[np.arange(p), dim_of_item] = lam_vec
        sigma = lam_mat @ phi @ lam_mat.T
        sigma[np.arange(p), np.arange(p)] += theta_vec
        return sigma

    def _ml_discrepancy(params: NDArray[np.float64]) -> float:
        sigma = _implied_sigma(params)
        sign_sig, logdet_sig = np.linalg.slogdet(sigma)
        if sign_sig <= 0:
            return 1e6
        try:
            trace_term = float(np.trace(np.linalg.solve(sigma, corr)))
        except np.linalg.LinAlgError:
            return 1e6
        val = float(logdet_sig + trace_term - logdet_s - p)
        return max(0.0, val) if math.isfinite(val) else 1e6

    res = minimize(
        _ml_discrepancy,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 160, "ftol": 1e-8},
    )
    f_ml = max(0.0, float(res.fun))
    sigma_hat = _implied_sigma(res.x)
    # Standardized CFA loadings
    est_lam = res.x[:p]
    est_theta = res.x[p : 2 * p]
    std_cfa_loadings = est_lam / np.sqrt(np.maximum(1e-9, est_lam**2 + est_theta))

    chi2_val = max(0.0, (sample_count - 1.0) * f_ml)
    chi2_df = chi2_val / float(df)

    chi2_null = max(0.0, -(sample_count - 1.0) * float(logdet_s))
    df_null = p * (p - 1) // 2
    denom_cfi = max(1e-9, chi2_null - df_null)
    cfi = float(np.clip(1.0 - max(0.0, chi2_val - df) / denom_cfi, 0.0, 1.0))
    null_ratio = chi2_null / float(max(1, df_null))
    tli = (
        float(np.clip((null_ratio - chi2_df) / max(1e-9, null_ratio - 1.0), 0.0, 1.05))
        if null_ratio > 1.0
        else 1.0
    )
    rmsea = math.sqrt(max(0.0, (chi2_val - df) / float(max(1, df * (sample_count - 1)))))
    diff = corr - sigma_hat
    tri_i, tri_j = np.tril_indices(p)
    srmr = float(math.sqrt(float(np.mean(diff[tri_i, tri_j] ** 2))))

    passed = (
        ranges["chi2_df"][0] <= chi2_df <= ranges["chi2_df"][1]
        and ranges["cfi"][0] <= cfi <= ranges["cfi"][1]
        and ranges["tli"][0] <= tli <= ranges["tli"][1]
        and ranges["rmsea"][0] <= rmsea <= ranges["rmsea"][1]
        and ranges["srmr"][0] <= srmr <= ranges["srmr"][1]
    )
    return (
        CbFitDiagnostic(
            available=True,
            chi2=chi2_val,
            df=df,
            chi2_df=chi2_df,
            cfi=cfi,
            tli=tli,
            rmsea=rmsea,
            srmr=srmr,
            converged=bool(res.success),
            passed=passed,
            note="" if res.success else "ML-CFA 近似收敛（建议检查样本量或单维度题数）",
        ),
        std_cfa_loadings,
    )


def _ols_r2(x_mat: NDArray[np.float64], y_vec: NDArray[np.float64]) -> float:
    n = len(y_vec)
    design = np.column_stack([np.ones(n, dtype=np.float64), x_mat])
    coef, *_ = np.linalg.lstsq(design, y_vec, rcond=None)
    resid = y_vec - design @ coef
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_vec - float(np.mean(y_vec))) ** 2))
    return float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0)) if ss_tot > 1e-12 else 0.0


def evaluate_sem_diagnostics(
    scored_matrix: NDArray[np.float64],
    item_specs: Sequence[SemItemSpec],
    sem_config: SemConfig,
    *,
    include_cb_fit: bool = True,
    include_efa: bool = True,
    bootstrap_reps: int = 200,
) -> SemDiagnosticReport:
    n, p = scored_matrix.shape
    global_ranges = sem_config.effective_ranges()
    warnings_list: list[str] = []

    dims_order: list[str] = []
    dim_indices_map: dict[str, list[int]] = {}
    for col_idx, spec in enumerate(item_specs):
        if spec.dimension not in dim_indices_map:
            dims_order.append(spec.dimension)
            dim_indices_map[spec.dimension] = []
        dim_indices_map[spec.dimension].append(col_idx)

    # SmartPLS 4 full-model Path Weighting Scheme + Mode A outer estimation
    pls = run_pls_sem_path_weighting(
        scored_matrix, dims_order, dim_indices_map, sem_config.paths
    )
    construct_scores = pls.construct_scores
    item_corr = _safe_corr_matrix(scored_matrix)

    init_loadings_all = np.full(p, 0.75, dtype=np.float64)
    for dim in dims_order:
        for col_idx, lam in zip(dim_indices_map[dim], pls.outer_loadings[dim], strict=True):
            init_loadings_all[col_idx] = float(lam)

    cb_fit: CbFitDiagnostic
    cfa_loadings_all: NDArray[np.float64] | None = None
    if include_cb_fit:
        cb_fit, cfa_loadings_all = _fit_cb_cfa(
            item_corr,
            [dim_indices_map[d] for d in dims_order],
            init_loadings_all,
            n,
            global_ranges,
        )
    else:
        cb_fit = CbFitDiagnostic(available=False, note="快速筛选阶段跳过 ML-CFA")

    use_cb_loadings = (
        sem_config.paradigm == PARADIGM_CB_SEM
        and cfa_loadings_all is not None
        and cb_fit.available
    )

    dim_results: list[DimensionDiagnostic] = []
    ave_by_dim: dict[str, float] = {}
    penalty = 0.0

    for dim in dims_order:
        col_indices = dim_indices_map[dim]
        block = scored_matrix[:, col_indices]
        dim_ranges = sem_config.effective_ranges(dim)
        alpha = pls.cronbach_alpha[dim]
        rho_a = pls.rho_a[dim]

        if use_cb_loadings and cfa_loadings_all is not None:
            loadings = cfa_loadings_all[col_indices]
            lam_sq = loadings**2
            sum_lam_sq = float(np.sum(loadings)) ** 2
            err_sum = float(np.sum(np.maximum(0.0, 1.0 - lam_sq)))
            cr = sum_lam_sq / max(1e-12, sum_lam_sq + err_sum)
            ave = float(np.mean(lam_sq))
        else:
            loadings = pls.outer_loadings[dim]
            cr = pls.cr[dim]
            ave = pls.ave[dim]

        ave_by_dim[dim] = ave
        min_lam = float(np.min(loadings))
        max_lam = float(np.max(loadings))
        item_loadings = tuple(
            (item_specs[c].label or item_specs[c].choice_key, float(lam))
            for c, lam in zip(col_indices, loadings, strict=True)
        )
        dim_mean = float(np.mean(block))
        dim_sd = float(np.std(block, ddof=1)) if block.size > 1 else 0.0

        issues: list[str] = []
        if len(col_indices) < 2:
            issues.append("题数少于 2，无法评估信度")
            penalty += 5.0
        else:
            ok_a, pen_a = _range_penalty(alpha, dim_ranges["alpha"], out_weight=24.0, mid_weight=2.0)
            penalty += pen_a
            if not ok_a:
                lo, hi = dim_ranges["alpha"]
                issues.append(f"α={alpha:.3f} ∉ [{lo:.2f}, {hi:.2f}]")

            ok_cr, pen_cr = _range_penalty(cr, dim_ranges["cr"], out_weight=22.0, mid_weight=1.5)
            penalty += pen_cr
            if not ok_cr:
                lo, hi = dim_ranges["cr"]
                issues.append(f"CR={cr:.3f} ∉ [{lo:.2f}, {hi:.2f}]")

            if sem_config.paradigm != PARADIGM_CB_SEM:
                ok_rho, pen_rho = _range_penalty(
                    rho_a, dim_ranges["rho_a"], out_weight=16.0, mid_weight=1.0
                )
                penalty += pen_rho
                if not ok_rho:
                    lo, hi = dim_ranges["rho_a"]
                    issues.append(f"\u03c1A={rho_a:.3f} ∉ [{lo:.2f}, {hi:.2f}]")

            ok_ave, pen_ave = _range_penalty(ave, dim_ranges["ave"], out_weight=24.0, mid_weight=2.0)
            penalty += pen_ave
            if not ok_ave:
                lo, hi = dim_ranges["ave"]
                issues.append(f"AVE={ave:.3f} ∉ [{lo:.2f}, {hi:.2f}]")

            lam_lo, lam_hi = dim_ranges["loading"]
            if min_lam < lam_lo:
                issues.append(f"最低载荷={min_lam:.3f} < {lam_lo:.2f}")
                penalty += 18.0 * (lam_lo - min_lam)
            if max_lam > lam_hi + 0.04:
                issues.append(f"最高载荷={max_lam:.3f} > {lam_hi + 0.04:.2f}")
                penalty += 10.0 * (max_lam - (lam_hi + 0.04))

        if len(col_indices) < 3:
            warnings_list.append(
                f"维度「{dim}」仅有 {len(col_indices)} 道题，SEM 通常建议每个维度至少 3 题"
            )

        dim_results.append(
            DimensionDiagnostic(
                dimension=dim,
                item_count=len(col_indices),
                cronbach_alpha=alpha,
                cr=cr,
                rho_a=rho_a,
                ave=ave,
                min_loading=min_lam,
                max_loading=max_lam,
                item_loadings=item_loadings,
                mean=dim_mean,
                sd=dim_sd,
                passed=not issues,
                issues=tuple(issues),
            )
        )

    # Discriminant Validity: Fornell-Larcker & Standard SmartPLS 4 HTMT
    m = len(dims_order)
    fl_mat = np.zeros((m, m), dtype=np.float64)
    htmt_mat = np.zeros((m, m), dtype=np.float64)
    fl_passed = True
    htmt_max = 0.0

    for i, dim_i in enumerate(dims_order):
        sqrt_ave_i = math.sqrt(max(0.0, ave_by_dim[dim_i]))
        fl_mat[i, i] = sqrt_ave_i
        cols_i = dim_indices_map[dim_i]
        mono_i = item_corr[np.ix_(cols_i, cols_i)]
        mono_i_vals = np.abs(mono_i[np.triu_indices(len(cols_i), k=1)])
        mean_mono_i = float(np.mean(mono_i_vals)) if mono_i_vals.size > 0 else 1.0

        for j in range(i + 1, m):
            dim_j = dims_order[j]
            r_ij = float(pls.construct_corr[i, j])
            abs_r = abs(r_ij)
            fl_mat[i, j] = r_ij
            fl_mat[j, i] = r_ij
            sqrt_ave_j = math.sqrt(max(0.0, ave_by_dim[dim_j]))
            if abs_r >= sqrt_ave_i or abs_r >= sqrt_ave_j:
                fl_passed = False
                penalty += 15.0 * max(0.0, abs_r - min(sqrt_ave_i, sqrt_ave_j) + 0.02)

            cols_j = dim_indices_map[dim_j]
            mono_j = item_corr[np.ix_(cols_j, cols_j)]
            mono_j_vals = np.abs(mono_j[np.triu_indices(len(cols_j), k=1)])
            mean_mono_j = float(np.mean(mono_j_vals)) if mono_j_vals.size > 0 else 1.0
            hetero = np.abs(item_corr[np.ix_(cols_i, cols_j)])
            mean_hetero = float(np.mean(hetero)) if hetero.size > 0 else 0.0
            denom_htmt = math.sqrt(max(1e-9, mean_mono_i * mean_mono_j))
            htmt_val = mean_hetero / denom_htmt
            htmt_mat[i, j] = htmt_val
            htmt_mat[j, i] = htmt_val
            htmt_max = max(htmt_max, htmt_val)

    htmt_lo, htmt_hi = global_ranges["htmt"]
    htmt_passed = (htmt_max <= htmt_hi) and (m < 2 or htmt_max >= htmt_lo or not sem_config.paths)
    if htmt_max > htmt_hi:
        penalty += 25.0 * (htmt_max - htmt_hi)

    efa = (
        _compute_efa(scored_matrix, max(1, m), global_ranges["kmo"])
        if include_efa
        else EfaDiagnostic(available=False, note="快速筛选阶段跳过 EFA")
    )
    if efa.available:
        _, pen_kmo = _range_penalty(efa.kmo, global_ranges["kmo"], out_weight=14.0, mid_weight=0.5)
        penalty += pen_kmo

    if cb_fit.available and sem_config.paradigm == PARADIGM_CB_SEM:
        _, p_cfi = _range_penalty(cb_fit.cfi, global_ranges["cfi"], out_weight=20.0, mid_weight=1.0)
        _, p_tli = _range_penalty(cb_fit.tli, global_ranges["tli"], out_weight=18.0, mid_weight=1.0)
        _, p_rm = _range_penalty(
            cb_fit.rmsea, global_ranges["rmsea"], out_weight=24.0, mid_weight=1.5
        )
        _, p_sr = _range_penalty(
            cb_fit.srmr, global_ranges["srmr"], out_weight=24.0, mid_weight=1.5
        )
        _, p_ch = _range_penalty(
            cb_fit.chi2_df, global_ranges["chi2_df"], out_weight=6.0, mid_weight=0.4
        )
        penalty += p_cfi + p_tli + p_rm + p_sr + p_ch

    # Structural paths & Two-Stage moderation
    active_paths = [
        path
        for path in sem_config.paths
        if path.enabled and path.source in construct_scores and path.target in construct_scores
    ]
    active_mods = [
        mod
        for mod in sem_config.moderations
        if mod.enabled
        and mod.predictor in construct_scores
        and mod.moderator in construct_scores
        and mod.outcome in construct_scores
    ]
    endogenous_dims = list(
        dict.fromkeys([*(p.target for p in active_paths), *(mod.outcome for mod in active_mods)])
    )
    path_results: list[PathDiagnostic] = []
    moderation_results: list[ModerationDiagnostic] = []
    r_squared_by_dim: dict[str, float] = {}
    edge_estimates: dict[tuple[str, str], tuple[float, float]] = {}
    vif_max = global_ranges["vif"][1]

    for target_dim in endogenous_dims:
        incoming_paths = [p for p in active_paths if p.target == target_dim]
        incoming_mods = [mod for mod in active_mods if mod.outcome == target_dim]
        if not incoming_paths and not incoming_mods:
            continue
        (
            predictor_names,
            mod_col_indices,
            betas,
            ses,
            t_vals,
            p_vals,
            vifs,
            r2,
            x_mat,
        ) = estimate_two_stage_structural_ols(
            construct_scores, target_dim, incoming_paths, incoming_mods
        )
        y_vec = construct_scores[target_dim]
        r_squared_by_dim[target_dim] = r2

        for p_spec in incoming_paths:
            idx = predictor_names.index(p_spec.source)
            est_b = float(betas[idx])
            est_se = float(ses[idx])
            t_val = float(t_vals[idx])
            p_val = float(p_vals[idx])
            vif_val = float(vifs[idx])
            edge_estimates[(p_spec.source, target_dim)] = (est_b, est_se)
            r2_excl = _ols_r2(np.delete(x_mat, idx, axis=1), y_vec) if x_mat.shape[1] > 1 else 0.0
            f2 = max(0.0, (r2 - r2_excl) / max(1e-6, 1.0 - r2))
            same_sign = (est_b * p_spec.beta > 0) if abs(p_spec.beta) > 1e-6 else True
            passed = same_sign and p_val < 0.05 and vif_val <= vif_max
            if not passed:
                penalty += 8.0
            penalty += 12.0 * abs(est_b - p_spec.beta)
            path_results.append(
                PathDiagnostic(
                    source=p_spec.source,
                    target=target_dim,
                    target_beta=p_spec.beta,
                    estimated_beta=est_b,
                    t_value=t_val,
                    p_value=p_val,
                    vif=vif_val,
                    f_squared=f2,
                    passed=passed,
                )
            )

        for mod, col_idx in mod_col_indices:
            est_b = float(betas[col_idx])
            t_val = float(t_vals[col_idx])
            p_val = float(p_vals[col_idx])
            same_sign = (est_b * mod.beta > 0) if abs(mod.beta) > 1e-6 else True
            passed = same_sign and p_val < 0.05
            if not passed:
                penalty += 10.0
            penalty += 14.0 * abs(est_b - mod.beta)
            moderation_results.append(
                ModerationDiagnostic(
                    predictor=mod.predictor,
                    moderator=mod.moderator,
                    outcome=mod.outcome,
                    target_beta=mod.beta,
                    estimated_beta=est_b,
                    t_value=t_val,
                    p_value=p_val,
                    passed=passed,
                )
            )

    # Mediation indirect effects (Sobel + percentile bootstrap on PLS scores)
    mediation_results: list[MediationDiagnostic] = []
    boot_rng = np.random.default_rng(20261222)
    for src, med, out, has_direct in detect_mediation_chains(active_paths):
        a_est, se_a = edge_estimates.get((src, med), (0.0, 1.0))
        b_est, se_b = edge_estimates.get((med, out), (0.0, 1.0))
        direct_pair = edge_estimates.get((src, out))
        direct_est = direct_pair[0] if (has_direct and direct_pair is not None) else None
        indirect = a_est * b_est
        sobel_se = math.sqrt(max(1e-12, (b_est**2) * (se_a**2) + (a_est**2) * (se_b**2)))
        sobel_z = indirect / sobel_se
        sobel_p = float(2.0 * student_t.sf(abs(sobel_z), df=max(1, n - 3)))

        if bootstrap_reps > 0 and n >= 10:
            x_v = construct_scores[src]
            m_v = construct_scores[med]
            y_v = construct_scores[out]
            boot_ab = np.empty(bootstrap_reps, dtype=np.float64)
            for b_idx in range(bootstrap_reps):
                idx_s = boot_rng.integers(0, n, size=n)
                xb, mb, yb = x_v[idx_s], m_v[idx_s], y_v[idx_s]
                x_c = xb - xb.mean()
                a_b = float(np.dot(x_c, mb - mb.mean())) / max(1e-12, float(np.dot(x_c, x_c)))
                design = np.column_stack([np.ones(n, dtype=np.float64), xb, mb])
                coef, *_ = np.linalg.lstsq(design, yb, rcond=None)
                boot_ab[b_idx] = a_b * float(coef[2])
            ci_low = float(np.percentile(boot_ab, 2.5))
            ci_high = float(np.percentile(boot_ab, 97.5))
        else:
            ci_low = indirect - 1.96 * sobel_se
            ci_high = indirect + 1.96 * sobel_se

        sig_indirect = (ci_low > 0.0 and ci_high > 0.0) or (ci_low < 0.0 and ci_high < 0.0)
        if not sig_indirect:
            med_type = "无显著中介"
        elif direct_est is None:
            med_type = "完全中介"
        else:
            direct_diag = next(
                (p_r for p_r in path_results if p_r.source == src and p_r.target == out), None
            )
            med_type = "部分中介" if (direct_diag and direct_diag.p_value < 0.05) else "完全中介"

        mediation_results.append(
            MediationDiagnostic(
                source=src,
                mediator=med,
                outcome=out,
                path_a=a_est,
                path_b=b_est,
                indirect_effect=indirect,
                direct_effect=direct_est,
                sobel_z=sobel_z,
                sobel_p=sobel_p,
                boot_ci_low=ci_low,
                boot_ci_high=ci_high,
                mediation_type=med_type,
                passed=sig_indirect,
            )
        )

    cb_required_pass = (
        cb_fit.passed if (sem_config.paradigm == PARADIGM_CB_SEM and cb_fit.available) else True
    )
    efa_required_pass = efa.passed if efa.available else True
    overall_passed = (
        all(d.passed for d in dim_results)
        and fl_passed
        and htmt_passed
        and efa_required_pass
        and cb_required_pass
        and all(p_r.passed for p_r in path_results)
        and all(m_r.passed for m_r in moderation_results)
    )

    return SemDiagnosticReport(
        sample_count=n,
        paradigm=sem_config.paradigm,
        dimensions_order=tuple(dims_order),
        dimension_results=tuple(dim_results),
        fornell_larcker_matrix=tuple(tuple(float(v) for v in row) for row in fl_mat),
        fornell_larcker_passed=fl_passed,
        htmt_matrix=tuple(tuple(float(v) for v in row) for row in htmt_mat),
        htmt_max=htmt_max,
        htmt_passed=htmt_passed,
        efa=efa,
        cb_fit=cb_fit,
        path_results=tuple(path_results),
        mediation_results=tuple(mediation_results),
        moderation_results=tuple(moderation_results),
        r_squared_by_dimension=r_squared_by_dim,
        overall_passed=overall_passed,
        penalty_score=penalty,
        warnings=tuple(warnings_list),
    )


__all__ = [
    "CbFitDiagnostic",
    "DimensionDiagnostic",
    "EfaDiagnostic",
    "MediationDiagnostic",
    "ModerationDiagnostic",
    "PathDiagnostic",
    "SemDiagnosticReport",
    "SemItemSpec",
    "evaluate_sem_diagnostics",
]
