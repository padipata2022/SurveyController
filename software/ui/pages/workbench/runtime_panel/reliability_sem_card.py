from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator
from PySide6.QtWidgets import QFileDialog, QGridLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CompactDoubleSpinBox,
    FluentIcon,
    IndicatorPosition,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    SimpleExpandGroupSettingCard,
    StrongBodyLabel,
    SwitchButton,
)
from surveycore.core.psychometrics.psychometric import (
    MAX_TARGET_ALPHA,
    MIN_TARGET_ALPHA,
    normalize_target_alpha,
)

from software.core.config.schema import DEFAULT_TARGET_ALPHA, RuntimeConfig
from software.core.psychometrics.sem_generator import (
    SemSimulationResult,
    export_sem_simulation_csv,
    export_sem_simulation_excel,
    simulate_sem_dataset,
)
from software.core.psychometrics.sem_spec import (
    CONTROL_MODE_BASIC,
    CONTROL_MODE_CB_SEM,
    CONTROL_MODE_PLS_SEM,
    PARADIGM_CB_SEM,
    PARADIGM_PLS_SEM,
    SemConfig,
    compute_sem_signature,
    default_ranges_for_paradigm,
    find_rule_conflicts_with_sem,
)
from software.ui.helpers.message_bar import InfoBar
from software.ui.helpers.theme_style import (
    apply_accent_text_color,
    apply_muted_text_color,
    apply_transparent_surface,
)
from software.ui.pages.workbench.shared.layout_helpers import (
    hbox,
    make_button,
    make_line_edit,
    vbox,
)
from software.ui.pages.workbench.strategy.sem_diagnostics_panel import (
    SemDiagnosticsReportWidget,
)
from software.ui.widgets.setting_cards import set_widget_enabled_with_opacity

# (metric_key, label, ref_hint, min_val, max_val, step, decimals, visible_modes)
_RANGE_SPECS: tuple[tuple[str, str, str, float, float, float, int, tuple[str, ...]], ...] = (
    ("alpha", "Cronbach α", "推荐 0.76-0.90", 0.50, 0.99, 0.02, 2, (CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM)),
    ("cr", "组合信度 CR", "推荐 0.80-0.94", 0.50, 0.99, 0.02, 2, (CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM)),
    ("rho_a", "Dijkstra \u03c1A", "推荐 0.76-0.92", 0.50, 0.99, 0.02, 2, (CONTROL_MODE_PLS_SEM,)),
    ("ave", "收敛效度 AVE", "推荐 0.55-0.76", 0.30, 0.95, 0.02, 2, (CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM)),
    ("loading", "因子载荷 λ", "推荐 0.70-0.90", 0.40, 0.98, 0.02, 2, (CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM)),
    ("htmt", "区分效度 HTMT", "严格 < 0.85", 0.00, 0.95, 0.02, 2, (CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM)),
    ("vif", "内模型 VIF", "理想 < 3.0", 1.00, 10.00, 0.20, 2, (CONTROL_MODE_PLS_SEM,)),
    ("kmo", "KMO 适度性", "理想 ≥ 0.80", 0.50, 0.99, 0.02, 2, (CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM)),
    ("cfi", "拟合指数 CFI", "理想 ≥ 0.95", 0.80, 1.00, 0.01, 3, (CONTROL_MODE_CB_SEM,)),
    ("tli", "拟合指数 TLI", "理想 ≥ 0.95", 0.80, 1.05, 0.01, 3, (CONTROL_MODE_CB_SEM,)),
    ("rmsea", "误差 RMSEA", "理想 ≤ 0.05", 0.00, 0.15, 0.01, 3, (CONTROL_MODE_CB_SEM,)),
    ("srmr", "残差 SRMR", "理想 ≤ 0.05", 0.00, 0.15, 0.01, 3, (CONTROL_MODE_CB_SEM,)),
    ("chi2_df", "卡方比 χ²/df", "理想 1.0-2.5", 0.50, 6.00, 0.20, 2, (CONTROL_MODE_CB_SEM,)),
    ("exo_corr", "外生潜变量相关", "建议 0.05-0.25", 0.00, 0.50, 0.02, 2, (CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM)),
)


class ReliabilitySemCard(SimpleExpandGroupSettingCard):
    """Unified Run Setup card for Basic α reliability and PLS-SEM / CB-SEM interval control."""

    reliabilityToggled = Signal(bool)
    alphaChanged = Signal(float)
    semConfigChanged = Signal(dict)

    def __init__(
        self,
        snapshot_provider: Callable[[], RuntimeConfig],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            FluentIcon.CHECKBOX,
            "提升问卷信度与效度",
            "通过隐含态度模型调控量表一致性，或按 PLS-SEM / CB-SEM 目标区间生成可复现样本",
            parent,
        )
        self._snapshot_provider = snapshot_provider
        self._sem_config = SemConfig()
        self._target_n: int = 10
        self._loading = False
        self._last_result: SemSimulationResult | None = None
        self._report_expanded = False
        self._range_cells: dict[str, QWidget] = {}
        self._range_spins: dict[str, tuple[CompactDoubleSpinBox, CompactDoubleSpinBox]] = {}

        self._build_header()
        self._build_body()
        self._bind_events()
        self._apply_mode_visibility()
        self.setExpand(True)

    def _build_header(self) -> None:
        self.switchButton = SwitchButton(self, IndicatorPosition.RIGHT)
        self.switchButton.setOnText("开")
        self.switchButton.setOffText("关")
        self.addWidget(self.switchButton)

    def _build_body(self) -> None:
        self.content_container = QWidget(self)
        apply_transparent_surface(self.content_container)

        # Row 1: Control Mode SegmentedWidget
        self.mode_seg = SegmentedWidget(self.content_container)
        self.mode_seg.addItem(routeKey=CONTROL_MODE_BASIC, text="基础信度 (α)")
        self.mode_seg.addItem(routeKey=CONTROL_MODE_PLS_SEM, text="PLS-SEM 区间")
        self.mode_seg.addItem(routeKey=CONTROL_MODE_CB_SEM, text="CB-SEM 区间")
        self.mode_seg.setFixedHeight(34)
        self.mode_seg.setStyleSheet(
            "SegmentedItem{min-width:146px; min-height:26px; padding:4px 14px;}"
        )
        self.mode_seg.setCurrentItem(CONTROL_MODE_BASIC)

        align_v = Qt.AlignmentFlag.AlignVCenter
        mode_row = hbox(
            margins=0,
            spacing=12,
            items=(
                (BodyLabel("调控模式", self.content_container), 0, align_v),
                None,
                (self.mode_seg, 0, align_v),
            ),
        )

        # Section A: Basic α controls
        self.basic_section = QWidget(self.content_container)
        apply_transparent_surface(self.basic_section)
        self.alpha_edit = make_line_edit(
            self.basic_section, placeholder=f"{DEFAULT_TARGET_ALPHA:.2f}", fixed_width=100
        )
        validator = QDoubleValidator(MIN_TARGET_ALPHA, MAX_TARGET_ALPHA, 2, self.alpha_edit)
        validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.alpha_edit.setValidator(validator)
        basic_hint = CaptionLabel(
            "对量表题与量表型单选按隐含态度模型调控 Cronbach α 系数（推荐 0.70-0.90）",
            self.basic_section,
        )
        apply_muted_text_color(basic_hint, subtle=True)
        hbox(
            self.basic_section,
            margins=(0, 4, 0, 2),
            spacing=10,
            items=(
                vbox(
                    margins=0,
                    spacing=2,
                    items=(BodyLabel("目标 α 系数", self.basic_section), basic_hint),
                ),
                None,
                (self.alpha_edit, 0, align_v),
            ),
        )

        # Section B: PLS-SEM / CB-SEM interval controls + live simulation + inline diagnostics
        self.sem_section = QWidget(self.content_container)
        apply_transparent_surface(self.sem_section)

        self.model_summary_label = CaptionLabel("", self.sem_section)
        self.model_summary_label.setWordWrap(True)
        apply_accent_text_color(self.model_summary_label)

        self.conflict_warning_label = CaptionLabel("", self.sem_section)
        self.conflict_warning_label.setWordWrap(True)
        self.conflict_warning_label.setStyleSheet("color: #d13438;")
        self.conflict_warning_label.hide()

        self.paradigm_hint_label = CaptionLabel("", self.sem_section)
        self.paradigm_hint_label.setWordWrap(True)
        apply_muted_text_color(self.paradigm_hint_label, subtle=True)

        self.reset_ranges_btn = make_button(
            "恢复推荐区间",
            self.sem_section,
            icon=FluentIcon.SYNC,
            cls=PushButton,
            on_click=self._on_reset_ranges,
        )
        self.reset_ranges_btn.setFixedHeight(28)

        # 2-column target interval grid
        self.ranges_grid_host = QWidget(self.sem_section)
        apply_transparent_surface(self.ranges_grid_host)
        self.ranges_grid = QGridLayout(self.ranges_grid_host)
        self.ranges_grid.setContentsMargins(0, 2, 0, 2)
        self.ranges_grid.setHorizontalSpacing(18)
        self.ranges_grid.setVerticalSpacing(8)
        self._build_range_cells()

        # Action toolbar linked to target_spin N
        self.seed_edit = LineEdit(self.sem_section)
        self.seed_edit.setFixedWidth(132)
        self.seed_edit.setPlaceholderText("随机种子(可选)")
        self.seed_edit.setValidator(QIntValidator(1, 2_000_000_000, self.seed_edit))

        self.simulate_btn = make_button(
            "试算检验 (N=10)",
            self.sem_section,
            icon=FluentIcon.PLAY,
            cls=PrimaryPushButton,
            on_click=self._on_simulate_clicked,
        )
        self.simulate_btn.setFixedHeight(32)

        self.lock_btn = make_button(
            "锁定样本用于运行",
            self.sem_section,
            icon=FluentIcon.PIN,
            cls=PushButton,
            on_click=self._on_toggle_lock,
        )
        self.lock_btn.setFixedHeight(32)
        self.lock_btn.setEnabled(False)

        self.export_csv_btn = make_button(
            "导出 CSV",
            self.sem_section,
            icon=FluentIcon.SAVE,
            cls=PushButton,
            on_click=lambda: self._on_export("csv"),
        )
        self.export_csv_btn.setFixedHeight(32)
        self.export_csv_btn.setEnabled(False)

        self.export_xlsx_btn = make_button(
            "导出 Excel",
            self.sem_section,
            icon=FluentIcon.DOCUMENT,
            cls=PushButton,
            on_click=lambda: self._on_export("xlsx"),
        )
        self.export_xlsx_btn.setFixedHeight(32)
        self.export_xlsx_btn.setEnabled(False)

        self.sim_status_label = CaptionLabel(
            "点击「试算检验」将按当前目标份数 N 生成模拟样本，并核验各项指标是否落入目标区间",
            self.sem_section,
        )
        self.sim_status_label.setWordWrap(True)
        apply_muted_text_color(self.sim_status_label, subtle=True)

        self.lock_status_label = CaptionLabel("", self.sem_section)
        self.lock_status_label.setWordWrap(True)
        apply_accent_text_color(self.lock_status_label)
        self.lock_status_label.hide()

        self.toggle_report_btn = make_button(
            "展开完整诊断报告",
            self.sem_section,
            icon=FluentIcon.VIEW,
            cls=PushButton,
            on_click=self._on_toggle_report,
        )
        self.toggle_report_btn.setFixedHeight(28)
        self.toggle_report_btn.setEnabled(False)

        # Collapsible in-place 4-table diagnostics container
        self.report_container = QWidget(self.sem_section)
        apply_transparent_surface(self.report_container)
        self.report_widget = SemDiagnosticsReportWidget(self.report_container)
        self.report_widget.sizeChanged.connect(self._schedule_refresh_layout)
        vbox(self.report_container, margins=(0, 6, 0, 0), spacing=0, items=(self.report_widget,))
        self.report_container.hide()

        vbox(
            self.sem_section,
            margins=(0, 4, 0, 2),
            spacing=10,
            items=(
                self.model_summary_label,
                self.conflict_warning_label,
                hbox(
                    margins=0,
                    spacing=8,
                    items=(
                        (StrongBodyLabel("目标指标区间（[下限, 上限]）", self.sem_section), 0, align_v),
                        None,
                        (self.reset_ranges_btn, 0, align_v),
                    ),
                ),
                self.paradigm_hint_label,
                self.ranges_grid_host,
                hbox(
                    margins=(0, 4, 0, 0),
                    spacing=8,
                    items=(
                        (self.seed_edit, 0, align_v),
                        (self.simulate_btn, 0, align_v),
                        (self.lock_btn, 0, align_v),
                        (self.export_csv_btn, 0, align_v),
                        (self.export_xlsx_btn, 0, align_v),
                        None,
                    ),
                ),
                hbox(
                    margins=0,
                    spacing=10,
                    items=(
                        (
                            vbox(
                                margins=0,
                                spacing=2,
                                items=(self.sim_status_label, self.lock_status_label),
                            ),
                            1,
                        ),
                        (self.toggle_report_btn, 0, align_v),
                    ),
                ),
                self.report_container,
            ),
        )

        vbox(
            self.content_container,
            margins=(24, 12, 24, 14),
            spacing=10,
            items=(mode_row, self.basic_section, self.sem_section),
        )
        self.addGroupWidget(self.content_container)

    def _build_range_cells(self) -> None:
        align_v = Qt.AlignmentFlag.AlignVCenter
        for key, label_text, ref_hint, lo_bound, hi_bound, step, decimals, _modes in _RANGE_SPECS:
            cell = QWidget(self.ranges_grid_host)
            apply_transparent_surface(cell)
            lbl = BodyLabel(label_text, cell)
            hint = CaptionLabel(ref_hint, cell)
            apply_muted_text_color(hint, subtle=True)

            lo_spin = CompactDoubleSpinBox(cell)
            lo_spin.setRange(lo_bound, hi_bound)
            lo_spin.setSingleStep(step)
            lo_spin.setDecimals(decimals)
            lo_spin.setFixedWidth(96)
            lo_spin.setToolTip(f"{label_text} 下限（{ref_hint}）")

            hi_spin = CompactDoubleSpinBox(cell)
            hi_spin.setRange(lo_bound, hi_bound)
            hi_spin.setSingleStep(step)
            hi_spin.setDecimals(decimals)
            hi_spin.setFixedWidth(96)
            hi_spin.setToolTip(f"{label_text} 上限（{ref_hint}）")

            lo_spin.valueChanged.connect(lambda val, k=key: self._on_range_edited(k, 0, float(val)))
            hi_spin.valueChanged.connect(lambda val, k=key: self._on_range_edited(k, 1, float(val)))

            sep = CaptionLabel("-", cell)
            apply_muted_text_color(sep)
            hbox(
                cell,
                margins=0,
                spacing=6,
                items=(
                    (vbox(margins=0, spacing=1, items=(lbl, hint)), 1),
                    (lo_spin, 0, align_v),
                    (sep, 0, align_v),
                    (hi_spin, 0, align_v),
                ),
            )
            self._range_cells[key] = cell
            self._range_spins[key] = (lo_spin, hi_spin)

    def _bind_events(self) -> None:
        self.switchButton.checkedChanged.connect(self._on_switch_changed)
        self.mode_seg.currentItemChanged.connect(self._on_mode_changed)
        self.alpha_edit.editingFinished.connect(self._on_alpha_finished)

    def _on_switch_changed(self, checked: bool) -> None:
        set_widget_enabled_with_opacity(self.content_container, bool(checked))
        self.reliabilityToggled.emit(bool(checked))

    def _on_alpha_finished(self) -> None:
        alpha = normalize_target_alpha(self.alpha_edit.text(), default=DEFAULT_TARGET_ALPHA)
        with QSignalBlocker(self.alpha_edit):
            self.alpha_edit.setText(f"{alpha:.2f}")
        self.alphaChanged.emit(alpha)

    def _on_mode_changed(self, route_key: str) -> None:
        if self._loading:
            return
        mode = str(route_key or CONTROL_MODE_BASIC)
        self._sem_config.set_control_mode(mode, reset_ranges=False)
        self._sync_range_spins()
        self._apply_mode_visibility()
        self._refresh_context_summary(self._snapshot_provider())
        self._emit_sem_changed()

    def _on_reset_ranges(self) -> None:
        self._sem_config.metric_ranges = default_ranges_for_paradigm(self._sem_config.paradigm)
        self._sync_range_spins()
        self._emit_sem_changed()

    def _on_range_edited(self, key: str, bound_idx: int, value: float) -> None:
        if self._loading:
            return
        lo_spin, hi_spin = self._range_spins[key]
        lo_val = float(lo_spin.value())
        hi_val = float(hi_spin.value())
        if bound_idx == 0 and lo_val > hi_val:
            hi_val = lo_val
            with QSignalBlocker(hi_spin):
                hi_spin.setValue(hi_val)
        elif bound_idx == 1 and hi_val < lo_val:
            lo_val = hi_val
            with QSignalBlocker(lo_spin):
                lo_spin.setValue(lo_val)
        self._sem_config.metric_ranges[key] = (lo_val, hi_val)
        self._refresh_lock_status(self._snapshot_provider())
        self._emit_sem_changed()

    def _emit_sem_changed(self) -> None:
        if self._loading:
            return
        self.semConfigChanged.emit(self._sem_config.to_dict())

    def apply_config(self, cfg: RuntimeConfig) -> None:
        self._loading = True
        try:
            with QSignalBlocker(self.switchButton), QSignalBlocker(self.alpha_edit):
                self.switchButton.setChecked(bool(cfg.reliability_mode_enabled))
                alpha = normalize_target_alpha(
                    cfg.psycho_target_alpha, default=DEFAULT_TARGET_ALPHA
                )
                self.alpha_edit.setText(f"{alpha:.2f}")
            self._sem_config = SemConfig.from_dict(
                cfg.sem_config if isinstance(cfg.sem_config, dict) else None
            )
            with QSignalBlocker(self.mode_seg):
                self.mode_seg.setCurrentItem(self._sem_config.control_mode)
            self._sync_range_spins()
            set_widget_enabled_with_opacity(
                self.content_container, self.switchButton.isChecked()
            )
        finally:
            self._loading = False

        self._apply_mode_visibility()
        self._refresh_context_summary(cfg)

    def sync_context(self, cfg: RuntimeConfig) -> None:
        """Refresh target N, dimension summary, conflict warning, and lock validity from state."""
        self._loading = True
        try:
            incoming = SemConfig.from_dict(
                cfg.sem_config if isinstance(cfg.sem_config, dict) else None
            )
            prev_mode = self._sem_config.control_mode
            self._sem_config = incoming
            if incoming.control_mode != prev_mode:
                with QSignalBlocker(self.mode_seg):
                    self.mode_seg.setCurrentItem(incoming.control_mode)
            self._sync_range_spins()
        finally:
            self._loading = False
        self._apply_mode_visibility()
        self._refresh_context_summary(cfg)

    def _sync_range_spins(self) -> None:
        ranges = self._sem_config.effective_ranges()
        for key, (lo_spin, hi_spin) in self._range_spins.items():
            lo_val, hi_val = ranges[key]
            with QSignalBlocker(lo_spin), QSignalBlocker(hi_spin):
                lo_spin.setValue(float(lo_val))
                hi_spin.setValue(float(hi_val))

    def _repopulate_ranges_grid(self, mode: str) -> None:
        while self.ranges_grid.count():
            self.ranges_grid.takeAt(0)
        visible_keys: list[str] = []
        for key, *_rest, modes in _RANGE_SPECS:
            cell = self._range_cells[key]
            show = mode in modes
            cell.setVisible(show)
            if show:
                visible_keys.append(key)
        for idx, key in enumerate(visible_keys):
            row_i = idx // 2
            col_i = idx % 2
            self.ranges_grid.addWidget(self._range_cells[key], row_i, col_i)
            self.ranges_grid.setColumnStretch(col_i, 1)

    def _apply_mode_visibility(self) -> None:
        mode = self._sem_config.control_mode
        is_sem = mode in {CONTROL_MODE_PLS_SEM, CONTROL_MODE_CB_SEM}
        self.basic_section.setVisible(not is_sem)
        self.sem_section.setVisible(is_sem)
        if is_sem:
            self._repopulate_ranges_grid(mode)
            if mode == CONTROL_MODE_CB_SEM:
                self.paradigm_hint_label.setText(
                    "CB-SEM（ML-CFA 口径）：同步控制标准化载荷、CR/AVE 与拟合指数（CFI/TLI/RMSEA/SRMR/χ²/df）；"
                    "设置上下限可防止指标过低不达标或过高显得失真。"
                )
            else:
                self.paradigm_hint_label.setText(
                    "PLS-SEM（SmartPLS 4 口径）：采用 Path Weighting Scheme + Mode A + Two-Stage 调节求解；"
                    "设置上下限可同时确保信效度达标并避免 α/CR 过高失真。"
                )
        self._schedule_refresh_layout()

    def _refresh_context_summary(self, cfg: RuntimeConfig) -> None:
        target_n = max(1, int(getattr(cfg, "target", 10) or 10))
        self._target_n = target_n
        self.simulate_btn.setText(f"试算检验 (N={target_n})")

        entries = list(getattr(cfg, "question_entries", []) or [])
        grouped_items = [
            e for e in entries if str(getattr(e, "dimension", "") or "").strip()
        ]
        dims = list(
            dict.fromkeys(
                str(getattr(e, "dimension", "") or "").strip() for e in grouped_items
            )
        )
        path_cnt = len(self._sem_config.paths)
        mod_cnt = len(self._sem_config.moderations)
        rev_cnt = len(self._sem_config.reverse_question_nums)

        if not dims:
            self.model_summary_label.setText(
                "尚未配置维度分组：请先在「策略设置 → 维度分组」中划分维度并勾选量表题，再回来试算检验。"
            )
        else:
            parts = [f"{len(dims)} 个维度", f"{len(grouped_items)} 道量表题"]
            if path_cnt:
                parts.append(f"{path_cnt} 条结构路径")
            if mod_cnt:
                parts.append(f"{mod_cnt} 个调节效应")
            if rev_cnt:
                parts.append(f"{rev_cnt} 道反向题")
            parts.append(f"自动联动目标份数 N={target_n}")
            if target_n < 30:
                parts.append("（建议 N≥50 以稳定 SEM 估计）")
            self.model_summary_label.setText("模型概况：" + " · ".join(parts))

        conflicts = find_rule_conflicts_with_sem(getattr(cfg, "answer_rules", None), entries)
        if conflicts:
            conflict_text = "、".join(f"Q{n}" for n in conflicts)
            self.conflict_warning_label.setText(
                f"提示（条件规则冲突）：{conflict_text} 已纳入 SEM 维度且被条件规则设为目标题，"
                "运行时条件规则可能覆盖部分答案并导致实际指标偏离模拟结果。"
            )
            self.conflict_warning_label.show()
        else:
            self.conflict_warning_label.hide()

        self._refresh_lock_status(cfg)
        self._schedule_refresh_layout()

    def _refresh_lock_status(self, cfg: RuntimeConfig) -> None:
        entries = list(getattr(cfg, "question_entries", []) or [])
        info = list(getattr(cfg, "questions_info", []) or [])
        target_n = max(1, int(getattr(cfg, "target", 10) or 10))
        if self._sem_config.locked_seed is None or self._sem_config.locked_sample_count <= 0:
            self.lock_status_label.hide()
            self.lock_btn.setText("锁定样本用于运行")
            return
        current_sig = compute_sem_signature(
            self._sem_config, entries, info, self._sem_config.locked_sample_count
        )
        if (
            current_sig == self._sem_config.locked_signature
            and self._sem_config.locked_sample_count == target_n
        ):
            self.lock_status_label.setText(
                f"已锁定已验证样本（N={self._sem_config.locked_sample_count}，Seed={self._sem_config.locked_seed}），"
                "开始执行时将 100% 复现此批样本"
            )
            self.lock_status_label.show()
            self.lock_btn.setText("解除样本锁定")
        elif current_sig == self._sem_config.locked_signature:
            self.lock_status_label.setText(
                f"已锁定样本为 N={self._sem_config.locked_sample_count}，与当前目标份数 N={target_n} 不一致，"
                "请重新试算检验并锁定"
            )
            self.lock_status_label.show()
            self.lock_btn.setText("锁定样本用于运行")
        else:
            self.lock_status_label.setText(
                "检测到维度、路径或目标区间已变动，原锁定样本已失效，请重新试算检验并锁定"
            )
            self.lock_status_label.show()
            self.lock_btn.setText("锁定样本用于运行")

    def _toast(self, message: str, level: str = "warning") -> None:
        fn = (
            InfoBar.success
            if level == "success"
            else (InfoBar.error if level == "error" else InfoBar.warning)
        )
        fn(
            "",
            message,
            parent=self.window() or self,
            position=InfoBarPosition.TOP,
            duration=2800,
        )

    def _on_simulate_clicked(self) -> None:
        self.run_simulation()

    def run_simulation(self) -> SemSimulationResult | None:
        cfg = self._snapshot_provider()
        entries = list(getattr(cfg, "question_entries", []) or [])
        info = list(getattr(cfg, "questions_info", []) or [])
        n = max(1, int(getattr(cfg, "target", self._target_n) or self._target_n))
        if n < 20:
            self._toast("目标份数 N 小于 20 时无法稳定计算 SEM 指标，请先在上方将「目标份数」调至 ≥ 20", "warning")
            return None

        raw_seed = self.seed_edit.text().strip()
        fixed_seed = int(raw_seed) if raw_seed.isdigit() else None
        sem_cfg = SemConfig.from_dict(self._sem_config.to_dict())
        if not sem_cfg.enabled:
            sem_cfg.set_control_mode(PARADIGM_PLS_SEM)
        try:
            result = simulate_sem_dataset(
                entries,
                info,
                sem_cfg,
                sample_count=n,
                seed=fixed_seed,
                candidate_trials=12,
                bootstrap_reps=200,
            )
        except Exception as exc:
            self._toast(str(exc), "error")
            return None

        self._last_result = result
        self.lock_btn.setEnabled(True)
        self.export_csv_btn.setEnabled(True)
        self.export_xlsx_btn.setEnabled(True)
        self.toggle_report_btn.setEnabled(True)

        report = result.report
        mode_name = "CB-SEM" if report.paradigm == PARADIGM_CB_SEM else "PLS-SEM"
        if report.overall_passed:
            self.sim_status_label.setText(
                f"[已通过] 试算达标（{mode_name} · N={result.sample_count} · Seed={result.seed} · "
                f"HTMT={report.htmt_max:.3f} · KMO={report.efa.kmo:.3f}）"
            )
        else:
            warn_preview = "；".join(report.warnings[:2]) if report.warnings else "部分指标超出目标区间"
            self.sim_status_label.setText(
                f"[需调整] 部分指标待微调（{mode_name} · N={result.sample_count} · Seed={result.seed}）：{warn_preview}"
            )

        self.report_widget.render_result(result, sem_cfg)
        self._set_report_expanded(True)
        self._refresh_lock_status(cfg)
        return result

    def _on_toggle_lock(self) -> None:
        cfg = self._snapshot_provider()
        entries = list(getattr(cfg, "question_entries", []) or [])
        info = list(getattr(cfg, "questions_info", []) or [])
        target_n = max(1, int(getattr(cfg, "target", self._target_n) or self._target_n))
        if self._sem_config.locked_seed is not None and self._sem_config.locked_sample_count == target_n:
            current_sig = compute_sem_signature(self._sem_config, entries, info, target_n)
            if current_sig == self._sem_config.locked_signature:
                self._sem_config.locked_seed = None
                self._sem_config.locked_sample_count = 0
                self._sem_config.locked_signature = ""
                self._refresh_lock_status(cfg)
                self._emit_sem_changed()
                return

        if self._last_result is None:
            self._toast("请先点击「试算检验」生成一批模拟样本")
            return
        self._sem_config.locked_seed = int(self._last_result.seed)
        self._sem_config.locked_sample_count = int(self._last_result.sample_count)
        self._sem_config.locked_signature = str(self._last_result.signature)
        self._refresh_lock_status(cfg)
        self._emit_sem_changed()
        self._toast(
            f"已锁定样本（N={self._last_result.sample_count}，Seed={self._last_result.seed}）",
            "success",
        )

    def _on_export(self, fmt: str) -> None:
        if self._last_result is None:
            self._toast("请先点击「试算检验」生成模拟数据")
            return
        if fmt == "csv":
            path, _ = QFileDialog.getSaveFileName(
                self, "导出 SEM 模拟数据 (CSV)", "sem_simulated_data.csv", "CSV Files (*.csv)"
            )
            if not path:
                return
            export_sem_simulation_csv(self._last_result, path)
            self._toast(f"已导出 CSV：{path}", "success")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 SEM 模拟数据与诊断 (Excel)",
            "sem_simulated_data.xlsx",
            "Excel Files (*.xlsx)",
        )
        if not path:
            return
        export_sem_simulation_excel(self._last_result, path)
        self._toast(f"已导出 Excel（含原始提交 / 反向校正 / 诊断表）：{path}", "success")

    def _on_toggle_report(self) -> None:
        self._set_report_expanded(not self._report_expanded)

    def _set_report_expanded(self, expanded: bool) -> None:
        self._report_expanded = bool(expanded)
        self.report_container.setVisible(self._report_expanded)
        self.toggle_report_btn.setText("收起诊断报告" if self._report_expanded else "展开完整诊断报告")
        self._schedule_refresh_layout()

    def _schedule_refresh_layout(self) -> None:
        self._refresh_layout()
        QTimer.singleShot(0, self._refresh_layout)

    def _refresh_layout(self) -> None:
        if (layout := self.content_container.layout()) is not None:
            layout.activate()
        self.content_container.updateGeometry()
        self.viewLayout.activate()
        self.view.adjustSize()
        if self.isExpand:
            self.expandAni.stop()
            self._adjustViewSize()
            self.verticalScrollBar().setValue(0)


__all__ = ["ReliabilitySemCard"]
