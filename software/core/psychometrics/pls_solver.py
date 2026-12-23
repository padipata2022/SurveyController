from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import t as student_t

from software.core.psychometrics.sem_spec import ModerationSpec, StructuralPathSpec


@dataclass(frozen=True)
class PlsModelOutput:
    dimensions_order: tuple[str, ...]
    construct_scores: dict[str, NDArray[np.float64]]
    outer_weights: dict[str, NDArray[np.float64]]
    outer_loadings: dict[str, NDArray[np.float64]]
    cronbach_alpha: dict[str, float]
    rho_a: dict[str, float]
    cr: dict[str, float]
    ave: dict[str, float]
    construct_corr: NDArray[np.float64]
    converged: bool
    iterations: int


def _zscore_population(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Standardize columns using population std (ddof=0), matching SmartPLS 4 default."""
    means = np.mean(mat, axis=0, keepdims=True)
    stds = np.std(mat, axis=0, ddof=0, keepdims=True)
    safe = np.where(stds > 1e-12, stds, 1.0)
    return np.where(stds > 1e-12, (mat - means) / safe, 0.0)


def _zscore_vector_pop(vec: NDArray[np.float64]) -> NDArray[np.float64]:
    mean = float(np.mean(vec))
    std = float(np.std(vec, ddof=0))
    if std <= 1e-12:
        return np.zeros_like(vec, dtype=np.float64)
    return (vec - mean) / std


def _safe_corr_pop(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    z = _zscore_population(mat)
    n = max(1, mat.shape[0])
    corr = (z.T @ z) / float(n)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _cronbach_alpha_sample(block: NDArray[np.float64]) -> float:
    """Standard sample Cronbach's alpha (matches SPSS & SmartPLS 4)."""
    k = block.shape[1]
    if k < 2 or block.shape[0] < 3:
        return 0.0
    item_vars = np.var(block, axis=0, ddof=1)
    total_var = float(np.var(np.sum(block, axis=1), ddof=1))
    if total_var <= 1e-12:
        return 0.0
    return float((k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / total_var))


def _ols_no_intercept(x_mat: NDArray[np.float64], y_vec: NDArray[np.float64]) -> NDArray[np.float64]:
    coef, *_ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    return coef


def run_pls_sem_path_weighting(
    scored_matrix: NDArray[np.float64],
    dimensions_order: Sequence[str],
    dim_indices_map: dict[str, list[int]],
    paths: Sequence[StructuralPathSpec],
    *,
    max_iter: int = 300,
    stop_criterion: float = 1e-7,
) -> PlsModelOutput:
    """Run SmartPLS 4 style Mode A PLS-SEM with Path Weighting Scheme."""
    n = scored_matrix.shape[0]
    dims = list(dimensions_order)
    m = len(dims)
    z_all = _zscore_population(scored_matrix)

    dim_to_idx = {d: i for i, d in enumerate(dims)}
    predecessors: list[list[int]] = [[] for _ in range(m)]
    successors: list[list[int]] = [[] for _ in range(m)]
    for path in paths:
        if not path.enabled:
            continue
        if path.source in dim_to_idx and path.target in dim_to_idx and path.source != path.target:
            s_i, t_i = dim_to_idx[path.source], dim_to_idx[path.target]
            if s_i not in predecessors[t_i]:
                predecessors[t_i].append(s_i)
            if t_i not in successors[s_i]:
                successors[s_i].append(t_i)

    # Initialize outer weights uniformly (scaled so construct variance = 1)
    weights: list[NDArray[np.float64]] = []
    scores = np.zeros((n, m), dtype=np.float64)
    blocks_z = [z_all[:, dim_indices_map[d]] for d in dims]
    blocks_corr = [_safe_corr_pop(scored_matrix[:, dim_indices_map[d]]) for d in dims]

    for j in range(m):
        k = blocks_z[j].shape[1]
        w = np.ones(k, dtype=np.float64)
        denom = math.sqrt(max(1e-12, float(w @ blocks_corr[j] @ w)))
        w = w / denom
        weights.append(w)
        scores[:, j] = _zscore_vector_pop(blocks_z[j] @ w)

    converged = False
    iters_done = 0
    for it in range(1, max_iter + 1):
        iters_done = it
        c_mat = (scores.T @ scores) / float(max(1, n))
        c_mat = np.clip(c_mat, -1.0, 1.0)
        np.fill_diagonal(c_mat, 1.0)

        # Step 1: Inner approximation (Path Weighting Scheme)
        inner_proxy = np.zeros((n, m), dtype=np.float64)
        for j in range(m):
            preds = predecessors[j]
            succs = successors[j]
            if not preds and not succs:
                # Isolated construct: keep self-consistency via first PC / equal-weighted proxy
                inner_proxy[:, j] = scores[:, j]
                continue
            proxy = np.zeros(n, dtype=np.float64)
            if preds:
                betas = _ols_no_intercept(scores[:, preds], scores[:, j])
                proxy = proxy + scores[:, preds] @ betas
            for s_idx in succs:
                r_js = float(c_mat[j, s_idx])
                proxy = proxy + r_js * scores[:, s_idx]
            std_p = float(np.std(proxy, ddof=0))
            inner_proxy[:, j] = proxy / std_p if std_p > 1e-12 else scores[:, j]

        # Step 2: Outer weights update (Reflective Mode A)
        max_delta = 0.0
        for j in range(m):
            z_blk = blocks_z[j]
            w_raw = (z_blk.T @ inner_proxy[:, j]) / float(max(1, n))
            if float(np.sum(w_raw)) < 0:
                w_raw = -w_raw
            if float(np.linalg.norm(w_raw)) <= 1e-10:
                w_raw = np.ones(z_blk.shape[1], dtype=np.float64)
            denom = math.sqrt(max(1e-12, float(w_raw @ blocks_corr[j] @ w_raw)))
            w_new = w_raw / denom
            delta = float(np.max(np.abs(w_new - weights[j])))
            max_delta = max(max_delta, delta)
            weights[j] = w_new
            scores[:, j] = _zscore_vector_pop(z_blk @ w_new)

        if max_delta < stop_criterion:
            converged = True
            break

    # Final sign alignment & SmartPLS 4 construct metrics
    construct_scores: dict[str, NDArray[np.float64]] = {}
    outer_weights: dict[str, NDArray[np.float64]] = {}
    outer_loadings: dict[str, NDArray[np.float64]] = {}
    alphas: dict[str, float] = {}
    rho_as: dict[str, float] = {}
    crs: dict[str, float] = {}
    aves: dict[str, float] = {}

    for j, dim in enumerate(dims):
        z_blk = blocks_z[j]
        w = weights[j]
        sc = scores[:, j]
        loadings = np.clip((z_blk.T @ sc) / float(max(1, n)), -0.9999, 0.9999)
        if float(np.mean(loadings)) < 0:
            loadings = -loadings
            w = -w
            sc = -sc
            scores[:, j] = sc
            weights[j] = w

        construct_scores[dim] = sc
        outer_weights[dim] = w
        outer_loadings[dim] = loadings
        alphas[dim] = _cronbach_alpha_sample(scored_matrix[:, dim_indices_map[dim]])

        lam_sq = loadings**2
        sum_lam_sq = float(np.sum(loadings)) ** 2
        err_sum = float(np.sum(np.maximum(0.0, 1.0 - lam_sq)))
        crs[dim] = sum_lam_sq / max(1e-12, sum_lam_sq + err_sum)
        aves[dim] = float(np.mean(lam_sq))

        # Dijkstra-Henseler rho_A (exact formula used by SmartPLS 4)
        k = len(w)
        if k >= 2:
            s_mat = blocks_corr[j]
            s_off = s_mat - np.diag(np.diag(s_mat))
            ww = np.outer(w, w)
            ww_off = ww - np.diag(np.diag(ww))
            w_norm_sq = float(w @ w)
            denom_rho = float(w @ ww_off @ w)
            if denom_rho > 1e-12:
                rho_val = (w_norm_sq**2) * float(w @ s_off @ w) / denom_rho
                rho_as[dim] = float(np.clip(rho_val, 0.0, 1.0))
            else:
                rho_as[dim] = 0.0
        else:
            rho_as[dim] = 1.0

    construct_corr = np.clip((scores.T @ scores) / float(max(1, n)), -1.0, 1.0)
    np.fill_diagonal(construct_corr, 1.0)

    return PlsModelOutput(
        dimensions_order=tuple(dims),
        construct_scores=construct_scores,
        outer_weights=outer_weights,
        outer_loadings=outer_loadings,
        cronbach_alpha=alphas,
        rho_a=rho_as,
        cr=crs,
        ave=aves,
        construct_corr=construct_corr,
        converged=converged,
        iterations=iters_done,
    )


def estimate_two_stage_structural_ols(
    construct_scores: dict[str, NDArray[np.float64]],
    target_dim: str,
    incoming_paths: Sequence[StructuralPathSpec],
    incoming_mods: Sequence[ModerationSpec],
) -> tuple[
    list[str],
    list[tuple[ModerationSpec, int]],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    NDArray[np.float64],
]:
    """SmartPLS 4 Two-Stage structural equation estimation with Inner VIF & R^2."""
    y_vec = _zscore_vector_pop(construct_scores[target_dim])
    n = len(y_vec)
    predictor_names: list[str] = []
    predictor_cols: list[NDArray[np.float64]] = []
    for p_spec in incoming_paths:
        if p_spec.source not in predictor_names:
            predictor_names.append(p_spec.source)
            predictor_cols.append(_zscore_vector_pop(construct_scores[p_spec.source]))
    for mod in incoming_mods:
        for main_var in (mod.predictor, mod.moderator):
            if main_var not in predictor_names:
                predictor_names.append(main_var)
                predictor_cols.append(_zscore_vector_pop(construct_scores[main_var]))

    mod_col_indices: list[tuple[ModerationSpec, int]] = []
    for mod in incoming_mods:
        # SmartPLS 4 Two-Stage standardized interaction term: product of standardized LVs
        prod = _zscore_vector_pop(construct_scores[mod.predictor]) * _zscore_vector_pop(
            construct_scores[mod.moderator]
        )
        mod_col_indices.append((mod, len(predictor_cols)))
        predictor_cols.append(_zscore_vector_pop(prod))

    x_mat = np.column_stack(predictor_cols)
    k = x_mat.shape[1]
    design = np.column_stack([np.ones(n, dtype=np.float64), x_mat])
    coef, *_ = np.linalg.lstsq(design, y_vec, rcond=None)
    resid = y_vec - design @ coef
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_vec - float(np.mean(y_vec))) ** 2))
    r2 = float(np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0)) if ss_tot > 1e-12 else 0.0
    df_resid = max(1, n - k - 1)
    sigma2 = ss_res / float(df_resid)
    cov = sigma2 * np.linalg.pinv(design.T @ design)
    ses = np.sqrt(np.maximum(np.diag(cov)[1:], 1e-12))
    betas = coef[1:]
    t_vals = betas / ses
    p_vals = 2.0 * student_t.sf(np.abs(t_vals), df=df_resid)

    if k <= 1:
        vifs = np.ones(k, dtype=np.float64)
    else:
        r_x = _safe_corr_pop(x_mat)
        vifs = np.maximum(1.0, np.diag(np.linalg.pinv(r_x)))

    return predictor_names, mod_col_indices, betas, ses, t_vals, p_vals, vifs, r2, x_mat


__all__ = [
    "PlsModelOutput",
    "estimate_two_stage_structural_ols",
    "run_pls_sem_path_weighting",
]
