from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from software.core.psychometrics.ordinal import extract_option_texts

PARADIGM_PLS_SEM = "pls_sem"
PARADIGM_CB_SEM = "cb_sem"
VALID_PARADIGMS = frozenset({PARADIGM_PLS_SEM, PARADIGM_CB_SEM})

CONTROL_MODE_BASIC = "basic_alpha"
CONTROL_MODE_PLS_SEM = PARADIGM_PLS_SEM
CONTROL_MODE_CB_SEM = PARADIGM_CB_SEM
VALID_CONTROL_MODES = frozenset({CONTROL_MODE_BASIC, CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM})

MEAN_PRESET_LOW = "low"
MEAN_PRESET_CENTER = "center"
MEAN_PRESET_HIGH = "high"
MEAN_PRESET_CUSTOM = "custom"
VALID_MEAN_PRESETS = frozenset(
    {MEAN_PRESET_LOW, MEAN_PRESET_CENTER, MEAN_PRESET_HIGH, MEAN_PRESET_CUSTOM}
)

# Unified [low, high] target intervals: satisfy academic standards AND avoid unrealistic overfitting
PLS_SEM_DEFAULT_RANGES: dict[str, tuple[float, float]] = {
    "alpha": (0.76, 0.90),
    "cr": (0.82, 0.94),
    "rho_a": (0.76, 0.92),
    "ave": (0.58, 0.76),
    "loading": (0.72, 0.90),
    "htmt": (0.10, 0.78),
    "vif": (1.00, 2.80),
    "kmo": (0.75, 0.95),
    "cfi": (0.90, 0.995),
    "tli": (0.90, 0.995),
    "rmsea": (0.01, 0.08),
    "srmr": (0.01, 0.08),
    "chi2_df": (1.00, 3.00),
    "exo_corr": (0.05, 0.25),
}

CB_SEM_DEFAULT_RANGES: dict[str, tuple[float, float]] = {
    "alpha": (0.76, 0.90),
    "cr": (0.78, 0.93),
    "rho_a": (0.75, 0.92),
    "ave": (0.55, 0.75),
    "loading": (0.68, 0.88),
    "htmt": (0.10, 0.78),
    "vif": (1.00, 2.80),
    "kmo": (0.75, 0.95),
    "cfi": (0.92, 1.00),
    "tli": (0.91, 1.02),
    "rmsea": (0.00, 0.07),
    "srmr": (0.01, 0.07),
    "chi2_df": (0.80, 2.80),
    "exo_corr": (0.05, 0.25),
}

# Backwards-compatible scalar threshold defaults (derived from ranges)
PLS_SEM_DEFAULT_THRESHOLDS: dict[str, float] = {
    "alpha_min": 0.76,
    "cr_min": 0.82,
    "cr_max": 0.94,
    "ave_min": 0.58,
    "loading_min": 0.72,
    "htmt_max": 0.78,
    "vif_max": 2.80,
    "kmo_min": 0.75,
    "cfi_min": 0.90,
    "tli_min": 0.90,
    "rmsea_max": 0.08,
    "srmr_max": 0.08,
    "chi2_df_max": 3.00,
    "exo_corr_max": 0.25,
}

CB_SEM_DEFAULT_THRESHOLDS: dict[str, float] = {
    "alpha_min": 0.76,
    "cr_min": 0.78,
    "cr_max": 0.93,
    "ave_min": 0.55,
    "loading_min": 0.68,
    "htmt_max": 0.78,
    "vif_max": 2.80,
    "kmo_min": 0.75,
    "cfi_min": 0.92,
    "tli_min": 0.91,
    "rmsea_max": 0.07,
    "srmr_max": 0.07,
    "chi2_df_max": 2.80,
    "exo_corr_max": 0.25,
}


def default_ranges_for_paradigm(paradigm: str) -> dict[str, tuple[float, float]]:
    normalized = str(paradigm or PARADIGM_PLS_SEM).strip().lower()
    if normalized == PARADIGM_CB_SEM:
        return dict(CB_SEM_DEFAULT_RANGES)
    return dict(PLS_SEM_DEFAULT_RANGES)


def default_thresholds_for_paradigm(paradigm: str) -> dict[str, float]:
    normalized = str(paradigm or PARADIGM_PLS_SEM).strip().lower()
    if normalized == PARADIGM_CB_SEM:
        return dict(CB_SEM_DEFAULT_THRESHOLDS)
    return dict(PLS_SEM_DEFAULT_THRESHOLDS)


def _to_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if parsed != parsed:
        return default
    return parsed


def _to_optional_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed:
        return None
    return parsed


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _normalize_range_pair(raw: Any, default: tuple[float, float]) -> tuple[float, float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        lo = _to_float(raw[0], default[0])
        hi = _to_float(raw[1], default[1])
        return (lo, hi) if lo <= hi else (hi, lo)
    return default


@dataclass
class DimensionSemConfig:
    mean_preset: str = MEAN_PRESET_HIGH
    target_mean: float | None = None
    target_sd: float = 0.95
    alpha_min: float | None = None
    cr_min: float | None = None
    ave_min: float | None = None
    loading_min: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_preset": self.mean_preset,
            "target_mean": self.target_mean,
            "target_sd": self.target_sd,
            "alpha_min": self.alpha_min,
            "cr_min": self.cr_min,
            "ave_min": self.ave_min,
            "loading_min": self.loading_min,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> DimensionSemConfig:
        data = raw if isinstance(raw, Mapping) else {}
        preset = str(data.get("mean_preset") or MEAN_PRESET_HIGH).strip().lower()
        if preset not in VALID_MEAN_PRESETS:
            preset = MEAN_PRESET_HIGH
        target_mean = _to_optional_float(data.get("target_mean"))
        target_sd = _clamp(_to_float(data.get("target_sd"), 0.95), 0.35, 2.50)
        alpha_min = _to_optional_float(data.get("alpha_min"))
        cr_min = _to_optional_float(data.get("cr_min"))
        ave_min = _to_optional_float(data.get("ave_min"))
        loading_min = _to_optional_float(data.get("loading_min"))
        return cls(
            mean_preset=preset,
            target_mean=target_mean,
            target_sd=target_sd,
            alpha_min=_clamp(alpha_min, 0.50, 0.96) if alpha_min is not None else None,
            cr_min=_clamp(cr_min, 0.50, 0.98) if cr_min is not None else None,
            ave_min=_clamp(ave_min, 0.30, 0.90) if ave_min is not None else None,
            loading_min=_clamp(loading_min, 0.40, 0.95) if loading_min is not None else None,
        )


@dataclass
class StructuralPathSpec:
    source: str
    target: str
    beta: float = 0.35
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "beta": round(float(self.beta), 4),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> StructuralPathSpec | None:
        source = str(raw.get("source") or "").strip()
        target = str(raw.get("target") or "").strip()
        if not source or not target or source == target:
            return None
        beta = _clamp(_to_float(raw.get("beta"), 0.35), -0.85, 0.85)
        enabled = bool(raw.get("enabled", True))
        return cls(source=source, target=target, beta=beta, enabled=enabled)


@dataclass
class ModerationSpec:
    predictor: str
    moderator: str
    outcome: str
    beta: float = 0.22
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictor": self.predictor,
            "moderator": self.moderator,
            "outcome": self.outcome,
            "beta": round(float(self.beta), 4),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ModerationSpec | None:
        predictor = str(raw.get("predictor") or "").strip()
        moderator = str(raw.get("moderator") or "").strip()
        outcome = str(raw.get("outcome") or "").strip()
        if len({predictor, moderator, outcome}) < 3 or not (predictor and moderator and outcome):
            return None
        beta = _clamp(_to_float(raw.get("beta"), 0.22), -0.60, 0.60)
        enabled = bool(raw.get("enabled", True))
        return cls(
            predictor=predictor,
            moderator=moderator,
            outcome=outcome,
            beta=beta,
            enabled=enabled,
        )


@dataclass
class SemConfig:
    enabled: bool = False
    paradigm: str = PARADIGM_PLS_SEM
    metric_ranges: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(PLS_SEM_DEFAULT_RANGES)
    )
    global_thresholds: dict[str, float] = field(
        default_factory=lambda: dict(PLS_SEM_DEFAULT_THRESHOLDS)
    )
    dimension_settings: dict[str, DimensionSemConfig] = field(default_factory=dict)
    reverse_question_nums: list[int] = field(default_factory=list)
    paths: list[StructuralPathSpec] = field(default_factory=list)
    moderations: list[ModerationSpec] = field(default_factory=list)
    locked_seed: int | None = None
    locked_sample_count: int = 0
    locked_signature: str = ""

    def __post_init__(self) -> None:
        if self.paradigm not in VALID_PARADIGMS:
            self.paradigm = PARADIGM_PLS_SEM
        # If caller supplied paradigm=cb_sem without explicit metric_ranges, align defaults
        if (
            self.paradigm == PARADIGM_CB_SEM
            and self.metric_ranges == PLS_SEM_DEFAULT_RANGES
        ):
            self.metric_ranges = dict(CB_SEM_DEFAULT_RANGES)
        self._sync_legacy_thresholds_from_ranges()

    @property
    def control_mode(self) -> str:
        if not self.enabled:
            return CONTROL_MODE_BASIC
        return PARADIGM_CB_SEM if self.paradigm == PARADIGM_CB_SEM else CONTROL_MODE_PLS_SEM

    def set_control_mode(self, mode: str, *, reset_ranges: bool = False) -> None:
        normalized = str(mode or CONTROL_MODE_BASIC).strip().lower()
        if normalized == CONTROL_MODE_BASIC:
            self.enabled = False
            return
        self.enabled = True
        target_paradigm = PARADIGM_CB_SEM if normalized == PARADIGM_CB_SEM else PARADIGM_PLS_SEM
        changed = target_paradigm != self.paradigm
        self.paradigm = target_paradigm
        if reset_ranges or changed:
            self.metric_ranges = default_ranges_for_paradigm(target_paradigm)
            self._sync_legacy_thresholds_from_ranges()

    def _sync_legacy_thresholds_from_ranges(self) -> None:
        ranges = self.effective_ranges()
        self.global_thresholds = {
            "alpha_min": ranges["alpha"][0],
            "cr_min": ranges["cr"][0],
            "cr_max": ranges["cr"][1],
            "ave_min": ranges["ave"][0],
            "loading_min": ranges["loading"][0],
            "htmt_max": ranges["htmt"][1],
            "vif_max": ranges["vif"][1],
            "kmo_min": ranges["kmo"][0],
            "cfi_min": ranges["cfi"][0],
            "tli_min": ranges["tli"][0],
            "rmsea_max": ranges["rmsea"][1],
            "srmr_max": ranges["srmr"][1],
            "chi2_df_max": ranges["chi2_df"][1],
            "exo_corr_max": ranges["exo_corr"][1],
        }

    def effective_ranges(self, dimension: str | None = None) -> dict[str, tuple[float, float]]:
        base = default_ranges_for_paradigm(self.paradigm)
        for key, default_pair in base.items():
            if key in self.metric_ranges:
                base[key] = _normalize_range_pair(self.metric_ranges[key], default_pair)
        if dimension and (override := self.dimension_settings.get(dimension)):
            if override.alpha_min is not None:
                _lo, hi = base["alpha"]
                base["alpha"] = (override.alpha_min, max(hi, override.alpha_min + 0.04))
            if override.cr_min is not None:
                _lo, hi = base["cr"]
                base["cr"] = (override.cr_min, max(hi, override.cr_min + 0.04))
            if override.ave_min is not None:
                _lo, hi = base["ave"]
                base["ave"] = (override.ave_min, max(hi, override.ave_min + 0.06))
            if override.loading_min is not None:
                _lo, hi = base["loading"]
                base["loading"] = (override.loading_min, max(hi, override.loading_min + 0.06))
        return base

    def effective_thresholds(self, dimension: str | None = None) -> dict[str, float]:
        ranges = self.effective_ranges(dimension)
        return {
            "alpha_min": ranges["alpha"][0],
            "cr_min": ranges["cr"][0],
            "cr_max": ranges["cr"][1],
            "ave_min": ranges["ave"][0],
            "loading_min": ranges["loading"][0],
            "htmt_max": ranges["htmt"][1],
            "vif_max": ranges["vif"][1],
            "kmo_min": ranges["kmo"][0],
            "cfi_min": ranges["cfi"][0],
            "tli_min": ranges["tli"][0],
            "rmsea_max": ranges["rmsea"][1],
            "srmr_max": ranges["srmr"][1],
            "chi2_df_max": ranges["chi2_df"][1],
            "exo_corr_max": ranges["exo_corr"][1],
        }

    def resolve_target_mean_sd(self, dimension: str, option_count: int) -> tuple[float, float]:
        k = max(2, int(option_count or 5))
        cfg = self.dimension_settings.get(dimension) or DimensionSemConfig()
        mid = (k + 1) / 2.0
        span = (k - 1) / 2.0
        if cfg.mean_preset == MEAN_PRESET_LOW:
            mean = mid - 0.30 * span
        elif cfg.mean_preset == MEAN_PRESET_CENTER:
            mean = mid
        elif cfg.mean_preset == MEAN_PRESET_CUSTOM and cfg.target_mean is not None:
            mean = _clamp(cfg.target_mean, 1.2, k - 0.2)
        else:
            mean = mid + 0.32 * span
        raw_sd = cfg.target_sd
        if abs(raw_sd - 0.95) < 1e-6 and k != 5:
            # Auto-scale default SD proportionally to scale width (e.g. 4pt->0.80, 6pt->1.12, 7pt->1.28)
            raw_sd = 0.95 * ((k - 1) / 4.0)
        sd = _clamp(raw_sd, 0.35, max(0.8, 0.55 * k))
        return mean, sd

    def to_dict(self) -> dict[str, Any]:
        ranges = self.effective_ranges()
        self._sync_legacy_thresholds_from_ranges()
        return {
            "enabled": bool(self.enabled),
            "paradigm": self.paradigm,
            "metric_ranges": {
                k: [round(float(pair[0]), 4), round(float(pair[1]), 4)]
                for k, pair in ranges.items()
            },
            "global_thresholds": {
                k: round(float(v), 4) for k, v in self.global_thresholds.items()
            },
            "dimension_settings": {
                dim: cfg.to_dict() for dim, cfg in self.dimension_settings.items()
            },
            "reverse_question_nums": sorted(set(self.reverse_question_nums)),
            "paths": [path.to_dict() for path in self.paths],
            "moderations": [mod.to_dict() for mod in self.moderations],
            "locked_seed": self.locked_seed,
            "locked_sample_count": int(self.locked_sample_count or 0),
            "locked_signature": str(self.locked_signature or ""),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> SemConfig:
        data = raw if isinstance(raw, Mapping) else {}
        paradigm = str(data.get("paradigm") or PARADIGM_PLS_SEM).strip().lower()
        if paradigm not in VALID_PARADIGMS:
            paradigm = PARADIGM_PLS_SEM

        ranges = default_ranges_for_paradigm(paradigm)
        raw_ranges = data.get("metric_ranges")
        if isinstance(raw_ranges, Mapping):
            for key, default_pair in list(ranges.items()):
                if key in raw_ranges:
                    ranges[key] = _normalize_range_pair(raw_ranges.get(key), default_pair)
        elif isinstance(raw_thresh := data.get("global_thresholds"), Mapping):
            # Migrate older single-threshold configs seamlessly
            if "alpha_min" in raw_thresh:
                lo = _to_float(raw_thresh.get("alpha_min"), ranges["alpha"][0])
                ranges["alpha"] = (lo, max(ranges["alpha"][1], lo + 0.06))
            if "cr_min" in raw_thresh or "cr_max" in raw_thresh:
                lo = _to_float(raw_thresh.get("cr_min"), ranges["cr"][0])
                hi = _to_float(raw_thresh.get("cr_max"), ranges["cr"][1])
                ranges["cr"] = (min(lo, hi), max(lo, hi))
            if "ave_min" in raw_thresh:
                lo = _to_float(raw_thresh.get("ave_min"), ranges["ave"][0])
                ranges["ave"] = (lo, max(ranges["ave"][1], lo + 0.08))
            if "loading_min" in raw_thresh:
                lo = _to_float(raw_thresh.get("loading_min"), ranges["loading"][0])
                ranges["loading"] = (lo, max(ranges["loading"][1], lo + 0.08))
            if "htmt_max" in raw_thresh:
                hi = _to_float(raw_thresh.get("htmt_max"), ranges["htmt"][1])
                ranges["htmt"] = (min(ranges["htmt"][0], hi), hi)
            if "vif_max" in raw_thresh:
                hi = _to_float(raw_thresh.get("vif_max"), ranges["vif"][1])
                ranges["vif"] = (1.0, max(1.2, hi))
            if "kmo_min" in raw_thresh:
                lo = _to_float(raw_thresh.get("kmo_min"), ranges["kmo"][0])
                ranges["kmo"] = (lo, max(ranges["kmo"][1], lo + 0.05))
            if "cfi_min" in raw_thresh:
                lo = _to_float(raw_thresh.get("cfi_min"), ranges["cfi"][0])
                ranges["cfi"] = (lo, max(ranges["cfi"][1], lo + 0.03))
            if "tli_min" in raw_thresh:
                lo = _to_float(raw_thresh.get("tli_min"), ranges["tli"][0])
                ranges["tli"] = (lo, max(ranges["tli"][1], lo + 0.03))
            if "rmsea_max" in raw_thresh:
                hi = _to_float(raw_thresh.get("rmsea_max"), ranges["rmsea"][1])
                ranges["rmsea"] = (min(ranges["rmsea"][0], hi), hi)
            if "srmr_max" in raw_thresh:
                hi = _to_float(raw_thresh.get("srmr_max"), ranges["srmr"][1])
                ranges["srmr"] = (min(ranges["srmr"][0], hi), hi)
            if "chi2_df_max" in raw_thresh:
                hi = _to_float(raw_thresh.get("chi2_df_max"), ranges["chi2_df"][1])
                ranges["chi2_df"] = (min(ranges["chi2_df"][0], hi), hi)
            if "exo_corr_max" in raw_thresh:
                hi = _to_float(raw_thresh.get("exo_corr_max"), ranges["exo_corr"][1])
                ranges["exo_corr"] = (min(ranges["exo_corr"][0], hi), hi)

        dim_settings: dict[str, DimensionSemConfig] = {}
        raw_dims = data.get("dimension_settings")
        if isinstance(raw_dims, Mapping):
            for dim, val in raw_dims.items():
                name = str(dim or "").strip()
                if name and isinstance(val, Mapping):
                    dim_settings[name] = DimensionSemConfig.from_dict(val)

        rev_nums: set[int] = set()
        raw_rev = data.get("reverse_question_nums")
        if isinstance(raw_rev, (list, tuple, set)):
            for item in raw_rev:
                try:
                    num = int(item)
                except (TypeError, ValueError):
                    continue
                if num > 0:
                    rev_nums.add(num)

        paths: list[StructuralPathSpec] = []
        seen_paths: set[tuple[str, str]] = set()
        raw_paths = data.get("paths")
        if isinstance(raw_paths, list):
            for item in raw_paths:
                if not isinstance(item, Mapping):
                    continue
                spec = StructuralPathSpec.from_dict(item)
                if spec is None or (spec.source, spec.target) in seen_paths:
                    continue
                seen_paths.add((spec.source, spec.target))
                paths.append(spec)

        moderations: list[ModerationSpec] = []
        seen_mods: set[tuple[str, str, str]] = set()
        raw_mods = data.get("moderations")
        if isinstance(raw_mods, list):
            for item in raw_mods:
                if not isinstance(item, Mapping):
                    continue
                spec = ModerationSpec.from_dict(item)
                if spec is None:
                    continue
                key = (spec.predictor, spec.moderator, spec.outcome)
                if key in seen_mods:
                    continue
                seen_mods.add(key)
                moderations.append(spec)

        locked_seed_raw = data.get("locked_seed")
        locked_seed: int | None = None
        if locked_seed_raw is not None and str(locked_seed_raw).strip() != "":
            try:
                locked_seed = int(locked_seed_raw)
            except (TypeError, ValueError):
                locked_seed = None

        try:
            locked_count = max(0, int(data.get("locked_sample_count") or 0))
        except (TypeError, ValueError):
            locked_count = 0

        return cls(
            enabled=bool(data.get("enabled", False)),
            paradigm=paradigm,
            metric_ranges=ranges,
            dimension_settings=dim_settings,
            reverse_question_nums=sorted(rev_nums),
            paths=paths,
            moderations=moderations,
            locked_seed=locked_seed,
            locked_sample_count=locked_count,
            locked_signature=str(data.get("locked_signature") or "").strip(),
        )


def default_sem_config_dict() -> dict[str, Any]:
    return SemConfig().to_dict()


def normalize_sem_config_dict(raw: Any) -> dict[str, Any]:
    return SemConfig.from_dict(raw if isinstance(raw, Mapping) else None).to_dict()


def topological_sort_dimensions(
    dimensions: Sequence[str],
    paths: Sequence[StructuralPathSpec],
    moderations: Sequence[ModerationSpec] = (),
) -> tuple[list[str], bool, list[str]]:
    valid = list(dict.fromkeys(str(d).strip() for d in dimensions if str(d).strip()))
    valid_set = set(valid)
    indegree: dict[str, int] = {d: 0 for d in valid}
    adj: dict[str, list[str]] = {d: [] for d in valid}
    edges: set[tuple[str, str]] = set()

    def _add_edge(src: str, dst: str) -> None:
        if src in valid_set and dst in valid_set and src != dst and (src, dst) not in edges:
            edges.add((src, dst))
            adj[src].append(dst)
            indegree[dst] += 1

    for path in paths:
        if path.enabled:
            _add_edge(path.source, path.target)
    for mod in moderations:
        if mod.enabled:
            _add_edge(mod.predictor, mod.outcome)
            _add_edge(mod.moderator, mod.outcome)

    queue: deque[str] = deque(d for d in valid if indegree[d] == 0)
    ordered: list[str] = []
    while queue:
        node = queue.popleft()
        ordered.append(node)
        for nxt in adj[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    if len(ordered) == len(valid):
        return ordered, False, []
    remaining = [d for d in valid if d not in set(ordered)]
    return ordered + remaining, True, remaining


def detect_mediation_chains(
    paths: Sequence[StructuralPathSpec],
) -> list[tuple[str, str, str, bool]]:
    active = [p for p in paths if p.enabled]
    edge_set = {(p.source, p.target) for p in active}
    chains: list[tuple[str, str, str, bool]] = []
    seen: set[tuple[str, str, str]] = set()
    for p1 in active:
        for p2 in active:
            if p1.target == p2.source and p1.source != p2.target:
                key = (p1.source, p1.target, p2.target)
                if key not in seen:
                    seen.add(key)
                    chains.append(
                        (p1.source, p1.target, p2.target, (p1.source, p2.target) in edge_set)
                    )
    return chains


def find_rule_conflicts_with_sem(
    answer_rules: Sequence[Mapping[str, Any]] | None,
    entries: Sequence[Any],
) -> list[int]:
    """Return sorted question numbers that are both in a SEM dimension and targeted by answer rules."""
    sem_q_nums = {
        int(getattr(entry, "question_num", None) or idx)
        for idx, entry in enumerate(entries, start=1)
        if str(getattr(entry, "dimension", "") or "").strip()
    }
    if not sem_q_nums or not answer_rules:
        return []
    conflicts: set[int] = set()
    for rule in answer_rules:
        if not isinstance(rule, Mapping):
            continue
        raw_target = rule.get("target_question_num")
        try:
            t_num = int(raw_target or 0)
        except (TypeError, ValueError):
            t_num = 0
        if t_num in sem_q_nums:
            conflicts.add(t_num)
    return sorted(conflicts)


def compute_sem_signature(
    sem_config: SemConfig | Mapping[str, Any],
    entries: Sequence[Any],
    questions_info: Sequence[Any] | None,
    sample_count: int,
) -> str:
    cfg = sem_config if isinstance(sem_config, SemConfig) else SemConfig.from_dict(sem_config)
    info_map: dict[int, Any] = {}
    for item in questions_info or ():
        num = item.get("num") if isinstance(item, Mapping) else getattr(item, "num", 0)
        try:
            q_num = int(num or 0)
        except (TypeError, ValueError):
            q_num = 0
        if q_num > 0:
            info_map[q_num] = item

    entry_fingerprint: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries, start=1):
        dim = str(getattr(entry, "dimension", "") or "").strip()
        if not dim:
            continue
        q_num = int(getattr(entry, "question_num", None) or idx)
        info = info_map.get(q_num)
        entry_fingerprint.append(
            {
                "q_num": q_num,
                "type": str(getattr(entry, "question_type", "") or ""),
                "dim": dim,
                "options": int(getattr(entry, "option_count", 0) or 0),
                "rows": int(getattr(entry, "rows", 1) or 1),
                "option_texts": extract_option_texts(entry, info),
            }
        )

    cfg_payload = cfg.to_dict()
    cfg_payload.pop("locked_seed", None)
    cfg_payload.pop("locked_sample_count", None)
    cfg_payload.pop("locked_signature", None)
    blob = json.dumps(
        {
            "sample_count": int(sample_count),
            "config": cfg_payload,
            "entries": entry_fingerprint,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]


__all__ = [
    "CB_SEM_DEFAULT_RANGES",
    "CB_SEM_DEFAULT_THRESHOLDS",
    "CONTROL_MODE_BASIC",
    "CONTROL_MODE_CB_SEM",
    "CONTROL_MODE_PLS_SEM",
    "MEAN_PRESET_CENTER",
    "MEAN_PRESET_CUSTOM",
    "MEAN_PRESET_HIGH",
    "MEAN_PRESET_LOW",
    "PARADIGM_CB_SEM",
    "PARADIGM_PLS_SEM",
    "PLS_SEM_DEFAULT_RANGES",
    "PLS_SEM_DEFAULT_THRESHOLDS",
    "VALID_CONTROL_MODES",
    "DimensionSemConfig",
    "ModerationSpec",
    "SemConfig",
    "StructuralPathSpec",
    "compute_sem_signature",
    "default_ranges_for_paradigm",
    "default_sem_config_dict",
    "default_thresholds_for_paradigm",
    "detect_mediation_chains",
    "find_rule_conflicts_with_sem",
    "normalize_sem_config_dict",
    "topological_sort_dimensions",
]
