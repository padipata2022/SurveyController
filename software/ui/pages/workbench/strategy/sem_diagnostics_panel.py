from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIntValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHeaderView,
    QSizePolicy,
    QTableWidgetItem,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    FluentIcon,
    InfoBarPosition,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    SimpleCardWidget,
    SmoothScrollArea,
    StrongBodyLabel,
    TableWidget,
)

from software.core.psychometrics.sem_diagnostics import SemDiagnosticReport
from software.core.psychometrics.sem_generator import (
    SemSimulationResult,
    export_sem_simulation_csv,
    export_sem_simulation_excel,
    simulate_sem_dataset,
)
from software.core.psychometrics.sem_spec import (
    PARADIGM_CB_SEM,
    SemConfig,
    compute_sem_signature,
)
from software.ui.helpers.message_bar import InfoBar
from software.ui.helpers.theme_style import (
    apply_accent_text_color,
    apply_muted_text_color,
    apply_transparent_scroll_area,
    apply_transparent_surface,
)
from software.ui.pages.workbench.shared.layout_helpers import hbox, make_button, vbox
from software.ui.widgets.no_wheel import NoWheelSpinBox


def _make_readonly_table(
    parent: QWidget, headers: Sequence[str], min_height: int = 120
) -> TableWidget:
    table = TableWidget(parent)
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setMinimumSectionSize(44)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    table.setFixedHeight(min_height)
    return table


def _fit_table_height(table: TableWidget, *, min_h: int = 110, max_h: int = 260) -> None:
    rows = max(1, table.rowCount())
    header_h = max(32, table.horizontalHeader().height() or 36)
    row_h = 34
    target = max(min_h, min(max_h, header_h + rows * row_h + 10))
    table.setFixedHeight(target)


def _cell(text: str, *, alert: bool = False, ok: bool = False) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    if alert:
        item.setForeground(QColor("#d13438"))
    elif ok:
        item.setForeground(QColor("#107c10"))
    return item


def _out_of_range(val: float, bounds: tuple[float, float], *, eps: float = 1e-4) -> bool:
    return val < bounds[0] - eps or val > bounds[1] + eps


class SemDiagnosticsReportWidget(QWidget):
    """Scroll-free 4-table SEM diagnostics view suitable for embedding in Run Setup."""

    sizeChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_result: SemSimulationResult | None = None
        self._last_config: SemConfig = SemConfig()
        self._disc_mode: str = "htmt"
        apply_transparent_surface(self)
        self._build_ui()

    def _build_ui(self) -> None:
        self.summary_card = SimpleCardWidget(self)
        self.summary_title = StrongBodyLabel("尚未执行模拟检验", self.summary_card)
        self.summary_detail = CaptionLabel(
            "点击「试算检验」，将按当前目标份数 N、维度分组、反向题与结构路径生成模拟样本并输出全套指标",
            self.summary_card,
        )
        self.summary_detail.setWordWrap(True)
        apply_muted_text_color(self.summary_detail, subtle=True)
        vbox(
            self.summary_card,
            margins=(14, 10, 14, 10),
            spacing=4,
            items=(self.summary_title, self.summary_detail),
        )

        # Table 1: Reliability & Convergent Validity
        self.rel_card = SimpleCardWidget(self)
        self.rel_ref = CaptionLabel(
            "目标区间：α / CR / \u03c1A / AVE / 外载荷 λ 均按当前设定区间双向核验（SmartPLS 4 / ML-CFA 口径）",
            self.rel_card,
        )
        self.rel_ref.setWordWrap(True)
        apply_muted_text_color(self.rel_ref, subtle=True)
        self.rel_table = _make_readonly_table(
            self.rel_card,
            ("维度", "题数", "α", "CR", "\u03c1A", "AVE", "最低 λ", "均值", "SD", "结论"),
            min_height=130,
        )
        rel_hdr = self.rel_table.horizontalHeader()
        rel_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        rel_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        rel_hdr.setSectionResizeMode(9, QHeaderView.ResizeMode.ResizeToContents)
        vbox(
            self.rel_card,
            margins=(14, 10, 14, 10),
            spacing=6,
            items=(
                StrongBodyLabel("1. 信度与收敛效度（测量模型）", self.rel_card),
                self.rel_ref,
                self.rel_table,
            ),
        )

        # Table 2: Discriminant Validity
        self.disc_card = SimpleCardWidget(self)
        self.disc_seg = SegmentedWidget(self.disc_card)
        self.disc_seg.addItem(routeKey="htmt", text="HTMT 矩阵")
        self.disc_seg.addItem(routeKey="fl", text="Fornell-Larcker 矩阵")
        self.disc_seg.setFixedHeight(30)
        self.disc_seg.setStyleSheet(
            "SegmentedItem{min-width:176px; min-height:24px; padding:3px 16px;}"
        )
        self.disc_seg.setCurrentItem("htmt")
        self.disc_seg.currentItemChanged.connect(self._on_disc_mode_changed)
        self.disc_summary = CaptionLabel("", self.disc_card)
        self.disc_summary.setWordWrap(True)
        apply_muted_text_color(self.disc_summary)
        self.disc_table = _make_readonly_table(self.disc_card, ("维度",), min_height=120)
        vbox(
            self.disc_card,
            margins=(14, 10, 14, 10),
            spacing=6,
            items=(
                hbox(
                    margins=0,
                    spacing=10,
                    items=(
                        StrongBodyLabel("2. 区分效度", self.disc_card),
                        self.disc_seg,
                        None,
                    ),
                ),
                self.disc_summary,
                self.disc_table,
            ),
        )

        # Card 3: EFA + CB-SEM Fit
        self.fit_card = SimpleCardWidget(self)
        self.fit_ref = CaptionLabel(
            "参考范围：KMO ≥ 0.70（理想 ≥ 0.80），Bartlett p < 0.05；"
            "ML-CFA 拟合 χ²/df ≤ 3.0，CFI / TLI ≥ 0.90，RMSEA / SRMR ≤ 0.08",
            self.fit_card,
        )
        self.fit_ref.setWordWrap(True)
        apply_muted_text_color(self.fit_ref, subtle=True)
        self.efa_label = BodyLabel("EFA（KMO / Bartlett）：待检验", self.fit_card)
        self.cb_label = BodyLabel(
            "ML-CFA 整体拟合（χ²/df / CFI / TLI / RMSEA / SRMR）：待检验", self.fit_card
        )
        self.efa_label.setWordWrap(True)
        self.cb_label.setWordWrap(True)
        vbox(
            self.fit_card,
            margins=(14, 10, 14, 10),
            spacing=6,
            items=(
                StrongBodyLabel("3. 整体效度与模型拟合", self.fit_card),
                self.fit_ref,
                self.efa_label,
                self.cb_label,
            ),
        )

        # Card 4: Structural Paths, Mediation, Moderation
        self.path_card = SimpleCardWidget(self)
        path_ref = CaptionLabel(
            "SmartPLS 4 Two-Stage 结构回归：路径显著 p < 0.05（|t| ≥ 1.96），VIF < 3.0，"
            "f²：0.02 小 / 0.15 中 / 0.35 大；中介 95% Boot CI 不含 0 为显著",
            self.path_card,
        )
        path_ref.setWordWrap(True)
        apply_muted_text_color(path_ref, subtle=True)
        self.path_table = _make_readonly_table(
            self.path_card,
            ("结构路径", "目标 β", "模拟 β", "t 值", "p 值", "VIF", "f²", "R²", "结论"),
            min_height=110,
        )
        path_hdr = self.path_table.horizontalHeader()
        path_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        path_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        path_hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        path_hdr.setSectionResizeMode(8, QHeaderView.ResizeMode.ResizeToContents)
        self.med_mod_label = CaptionLabel("未配置中介链或调节效应", self.path_card)
        self.med_mod_label.setWordWrap(True)
        apply_muted_text_color(self.med_mod_label)
        vbox(
            self.path_card,
            margins=(14, 10, 14, 10),
            spacing=6,
            items=(
                StrongBodyLabel("4. 结构路径与中介 / 调节检验", self.path_card),
                path_ref,
                self.path_table,
                self.med_mod_label,
            ),
        )

        vbox(
            self,
            margins=0,
            spacing=10,
            items=(
                self.summary_card,
                self.rel_card,
                self.disc_card,
                self.fit_card,
                self.path_card,
            ),
        )

    def render_result(self, result: SemSimulationResult, sem_cfg: SemConfig) -> None:
        self._last_result = result
        self._last_config = SemConfig.from_dict(sem_cfg.to_dict())
        report = result.report
        ranges = self._last_config.effective_ranges()
        paradigm_label = "CB-SEM (ML-CFA)" if report.paradigm == PARADIGM_CB_SEM else "PLS-SEM (SmartPLS 4)"
        status_text = (
            f"[已通过] 全部核心指标落入目标区间（{paradigm_label} · N={result.sample_count} · Seed={result.seed}）"
            if report.overall_passed
            else f"[需调整] 部分指标超出目标区间（{paradigm_label} · N={result.sample_count} · Seed={result.seed}）"
        )
        self.summary_title.setText(status_text)
        notes = list(report.warnings)
        if not report.overall_passed:
            notes.append("可尝试增大目标份数 N、再次试算，或微调目标区间与路径强度")
        self.summary_detail.setText(
            "；".join(notes) if notes else "信度、收敛效度、区分效度、拟合度与结构路径均落入设定目标区间"
        )

        self.rel_ref.setText(
            f"当前目标区间：α [{ranges['alpha'][0]:.2f}, {ranges['alpha'][1]:.2f}] · "
            f"CR [{ranges['cr'][0]:.2f}, {ranges['cr'][1]:.2f}] · "
            f"\u03c1A [{ranges['rho_a'][0]:.2f}, {ranges['rho_a'][1]:.2f}] · "
            f"AVE [{ranges['ave'][0]:.2f}, {ranges['ave'][1]:.2f}] · "
            f"载荷 λ [{ranges['loading'][0]:.2f}, {ranges['loading'][1]:.2f}]"
        )

        # Table 1
        self.rel_table.setRowCount(len(report.dimension_results))
        for r_idx, d in enumerate(report.dimension_results):
            dim_ranges = self._last_config.effective_ranges(d.dimension)
            self.rel_table.setItem(r_idx, 0, _cell(d.dimension))
            self.rel_table.setItem(r_idx, 1, _cell(str(d.item_count)))
            self.rel_table.setItem(
                r_idx, 2, _cell(f"{d.cronbach_alpha:.3f}", alert=_out_of_range(d.cronbach_alpha, dim_ranges["alpha"]))
            )
            self.rel_table.setItem(
                r_idx, 3, _cell(f"{d.cr:.3f}", alert=_out_of_range(d.cr, dim_ranges["cr"]))
            )
            self.rel_table.setItem(
                r_idx,
                4,
                _cell(
                    f"{d.rho_a:.3f}",
                    alert=report.paradigm != PARADIGM_CB_SEM
                    and _out_of_range(d.rho_a, dim_ranges["rho_a"]),
                ),
            )
            self.rel_table.setItem(
                r_idx, 5, _cell(f"{d.ave:.3f}", alert=_out_of_range(d.ave, dim_ranges["ave"]))
            )
            self.rel_table.setItem(
                r_idx,
                6,
                _cell(
                    f"{d.min_loading:.3f}",
                    alert=d.min_loading < dim_ranges["loading"][0] - 1e-4,
                ),
            )
            self.rel_table.setItem(r_idx, 7, _cell(f"{d.mean:.2f}"))
            self.rel_table.setItem(r_idx, 8, _cell(f"{d.sd:.2f}"))
            self.rel_table.setItem(
                r_idx,
                9,
                _cell("达标" if d.passed else "; ".join(d.issues), alert=not d.passed, ok=d.passed),
            )
        _fit_table_height(self.rel_table, min_h=110, max_h=260)

        self._render_discriminant_table(report)

        # Card 3: EFA & CB-SEM Fit
        if report.paradigm == PARADIGM_CB_SEM:
            self.fit_ref.setText(
                f"当前目标区间：KMO [{ranges['kmo'][0]:.2f}, {ranges['kmo'][1]:.2f}]；"
                f"CFI [{ranges['cfi'][0]:.2f}, {ranges['cfi'][1]:.3f}] · "
                f"TLI [{ranges['tli'][0]:.2f}, {ranges['tli'][1]:.3f}] · "
                f"RMSEA [{ranges['rmsea'][0]:.2f}, {ranges['rmsea'][1]:.2f}] · "
                f"SRMR [{ranges['srmr'][0]:.2f}, {ranges['srmr'][1]:.2f}] · "
                f"χ²/df [{ranges['chi2_df'][0]:.2f}, {ranges['chi2_df'][1]:.2f}]"
            )
        else:
            self.fit_ref.setText(
                f"当前目标区间：KMO [{ranges['kmo'][0]:.2f}, {ranges['kmo'][1]:.2f}]（Bartlett p < 0.05）；"
                "PLS-SEM 模式下 ML-CFA 拟合指数仅供参考，切换至 CB-SEM 模式后纳入严格核验"
            )
        if report.efa.available:
            efa_tag = "达标" if report.efa.passed else "超出区间"
            self.efa_label.setText(
                f"EFA 检验：KMO = {report.efa.kmo:.3f}，Bartlett χ² = {report.efa.bartlett_chi2:.1f} "
                f"(df={report.efa.bartlett_df}, p={report.efa.bartlett_p:.4g})  [{efa_tag}]"
            )
        else:
            self.efa_label.setText(f"EFA 检验：{report.efa.note}")

        if report.cb_fit.available:
            cb_tag = (
                "参考"
                if report.paradigm != PARADIGM_CB_SEM
                else ("达标" if report.cb_fit.passed else "超出区间")
            )
            self.cb_label.setText(
                f"ML-CFA 拟合：χ²/df = {report.cb_fit.chi2_df:.3f} (df={report.cb_fit.df})，"
                f"CFI = {report.cb_fit.cfi:.3f}，TLI = {report.cb_fit.tli:.3f}，"
                f"RMSEA = {report.cb_fit.rmsea:.3f}，SRMR = {report.cb_fit.srmr:.3f}  [{cb_tag}]"
            )
        else:
            self.cb_label.setText(f"ML-CFA 拟合：{report.cb_fit.note}")

        # Card 4: Paths, Mediation, Moderation
        vif_hi = ranges["vif"][1]
        self.path_table.setRowCount(len(report.path_results))
        for r_idx, p in enumerate(report.path_results):
            r2 = report.r_squared_by_dimension.get(p.target, 0.0)
            self.path_table.setItem(r_idx, 0, _cell(f"{p.source} → {p.target}"))
            self.path_table.setItem(r_idx, 1, _cell(f"{p.target_beta:+.2f}"))
            self.path_table.setItem(r_idx, 2, _cell(f"{p.estimated_beta:+.3f}"))
            self.path_table.setItem(r_idx, 3, _cell(f"{p.t_value:.2f}"))
            self.path_table.setItem(
                r_idx,
                4,
                _cell("<0.001" if p.p_value < 0.001 else f"{p.p_value:.4f}", alert=p.p_value >= 0.05),
            )
            self.path_table.setItem(r_idx, 5, _cell(f"{p.vif:.2f}", alert=p.vif > vif_hi))
            self.path_table.setItem(r_idx, 6, _cell(f"{p.f_squared:.3f}"))
            self.path_table.setItem(r_idx, 7, _cell(f"{r2:.3f}"))
            self.path_table.setItem(
                r_idx, 8, _cell("显著达标" if p.passed else "未达标", alert=not p.passed, ok=p.passed)
            )
        _fit_table_height(self.path_table, min_h=96, max_h=240)

        extra_lines: list[str] = []
        for med in report.mediation_results:
            tag = "[达标]" if med.passed else "[未达标]"
            extra_lines.append(
                f"{tag} 中介 {med.source} → {med.mediator} → {med.outcome}："
                f"间接效应 a×b = {med.indirect_effect:+.3f}，"
                f"95% Boot CI = [{med.boot_ci_low:.3f}, {med.boot_ci_high:.3f}]（{med.mediation_type}）"
            )
        for mod in report.moderation_results:
            tag = "[达标]" if mod.passed else "[未达标]"
            p_str = "<0.001" if mod.p_value < 0.001 else f"{mod.p_value:.4f}"
            extra_lines.append(
                f"{tag} 调节 {mod.predictor} × {mod.moderator} → {mod.outcome}："
                f"目标 \u03b3 = {mod.target_beta:+.2f}，模拟 \u03b3 = {mod.estimated_beta:+.3f}（t={mod.t_value:.2f}, p={p_str}）"
            )
        self.med_mod_label.setText(
            "\n".join(extra_lines) if extra_lines else "未配置中介链或调节效应"
        )
        self.updateGeometry()
        self.sizeChanged.emit()

    def _on_disc_mode_changed(self, route_key: str) -> None:
        self._disc_mode = route_key
        if self._last_result is not None:
            self._render_discriminant_table(self._last_result.report)

    def _render_discriminant_table(self, report: SemDiagnosticReport) -> None:
        dims = report.dimensions_order
        n_dims = len(dims)
        htmt_lo, htmt_hi = self._last_config.effective_ranges()["htmt"]
        self.disc_table.setColumnCount(n_dims + 1)
        self.disc_table.setHorizontalHeaderLabels(["维度", *dims])
        self.disc_table.setRowCount(n_dims)

        if self._disc_mode == "htmt":
            status = "达标" if report.htmt_passed else "超出区间"
            self.disc_summary.setText(
                f"最大 HTMT = {report.htmt_max:.3f}（目标区间 [{htmt_lo:.2f}, {htmt_hi:.2f}]，{status}）"
            )
            for i, dim_i in enumerate(dims):
                self.disc_table.setItem(i, 0, _cell(dim_i))
                for j in range(n_dims):
                    if i == j:
                        self.disc_table.setItem(i, j + 1, _cell("-"))
                    elif j < i:
                        val = report.htmt_matrix[i][j]
                        self.disc_table.setItem(i, j + 1, _cell(f"{val:.3f}", alert=val > htmt_hi))
                    else:
                        self.disc_table.setItem(i, j + 1, _cell(""))
        else:
            status = "达标" if report.fornell_larcker_passed else "存在相关大于 √AVE"
            self.disc_summary.setText(f"对角线为 √AVE，下三角为维度相关系数（{status}）")
            for i, dim_i in enumerate(dims):
                self.disc_table.setItem(i, 0, _cell(dim_i))
                sqrt_ave_i = report.fornell_larcker_matrix[i][i]
                for j in range(n_dims):
                    if i == j:
                        self.disc_table.setItem(i, j + 1, _cell(f"{sqrt_ave_i:.3f}", ok=True))
                    elif j < i:
                        val = report.fornell_larcker_matrix[i][j]
                        sqrt_ave_j = report.fornell_larcker_matrix[j][j]
                        bad = abs(val) >= min(sqrt_ave_i, sqrt_ave_j)
                        self.disc_table.setItem(i, j + 1, _cell(f"{val:.3f}", alert=bad))
                    else:
                        self.disc_table.setItem(i, j + 1, _cell(""))
        _fit_table_height(self.disc_table, min_h=110, max_h=240)


class SemDiagnosticsPanel(QWidget):
    """Standalone scrollable diagnostics panel wrapping SemDiagnosticsReportWidget."""

    lockChanged = Signal(object, int, str)

    def __init__(
        self,
        context_provider: Callable[[], tuple[Sequence[Any], Sequence[Any], SemConfig]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._context_provider = context_provider
        self._last_result: SemSimulationResult | None = None
        apply_transparent_surface(self)
        self._build_ui()

    def _build_ui(self) -> None:
        self.control_card = SimpleCardWidget(self)
        self.sample_spin = NoWheelSpinBox(self.control_card)
        self.sample_spin.setRange(20, 5000)
        self.sample_spin.setValue(200)
        self.sample_spin.setFixedWidth(108)

        self.seed_edit = LineEdit(self.control_card)
        self.seed_edit.setFixedWidth(118)
        self.seed_edit.setPlaceholderText("随机种子(可选)")
        self.seed_edit.setValidator(QIntValidator(1, 2_000_000_000, self.seed_edit))

        self.run_btn = make_button(
            "开始模拟检验",
            self.control_card,
            icon=FluentIcon.PLAY,
            cls=PrimaryPushButton,
            on_click=self._on_run_clicked,
        )
        self.run_btn.setFixedHeight(32)

        self.lock_btn = make_button(
            "锁定样本用于运行",
            self.control_card,
            icon=FluentIcon.PIN,
            cls=PushButton,
            on_click=self._on_toggle_lock,
        )
        self.lock_btn.setFixedHeight(32)
        self.lock_btn.setEnabled(False)

        self.export_csv_btn = make_button(
            "导出 CSV",
            self.control_card,
            icon=FluentIcon.SAVE,
            cls=PushButton,
            on_click=lambda: self._on_export("csv"),
        )
        self.export_csv_btn.setFixedHeight(32)
        self.export_csv_btn.setEnabled(False)

        self.export_xlsx_btn = make_button(
            "导出 Excel",
            self.control_card,
            icon=FluentIcon.DOCUMENT,
            cls=PushButton,
            on_click=lambda: self._on_export("xlsx"),
        )
        self.export_xlsx_btn.setFixedHeight(32)
        self.export_xlsx_btn.setEnabled(False)

        self.lock_status_label = CaptionLabel("", self.control_card)
        apply_accent_text_color(self.lock_status_label)

        align_v = Qt.AlignmentFlag.AlignVCenter
        vbox(
            self.control_card,
            margins=(14, 12, 14, 12),
            spacing=8,
            items=(
                hbox(
                    margins=0,
                    spacing=8,
                    items=(
                        (CaptionLabel("试算样本量 N", self.control_card), 0, align_v),
                        (self.sample_spin, 0, align_v),
                        (self.seed_edit, 0, align_v),
                        (self.run_btn, 0, align_v),
                        (self.lock_btn, 0, align_v),
                        (self.export_csv_btn, 0, align_v),
                        (self.export_xlsx_btn, 0, align_v),
                        None,
                    ),
                ),
                self.lock_status_label,
            ),
        )

        self.scroll_area = SmoothScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        apply_transparent_scroll_area(self.scroll_area)
        self.report_widget = SemDiagnosticsReportWidget(self.scroll_area)
        self.scroll_area.setWidget(self.report_widget)

        self.rel_table = self.report_widget.rel_table
        self.disc_table = self.report_widget.disc_table
        self.path_table = self.report_widget.path_table

        vbox(self, margins=0, spacing=10, items=(self.control_card, (self.scroll_area, 1)))

    def sync_target_sample_count(self, target: int) -> None:
        if target >= 20:
            self.sample_spin.setValue(int(target))

    def refresh_lock_status(self) -> None:
        entries, info, sem_cfg = self._context_provider()
        if sem_cfg.locked_seed is None or sem_cfg.locked_sample_count <= 0:
            self.lock_status_label.setText("")
            self.lock_btn.setText("锁定样本用于运行")
            return
        current_sig = compute_sem_signature(sem_cfg, entries, info, sem_cfg.locked_sample_count)
        if current_sig == sem_cfg.locked_signature:
            self.lock_status_label.setText(
                f"已锁定已验证样本（N={sem_cfg.locked_sample_count}，Seed={sem_cfg.locked_seed}），"
                "当运行目标份数等于该 N 时将直接复用此批样本"
            )
            self.lock_btn.setText("解除样本锁定")
        else:
            self.lock_status_label.setText(
                "检测到维度/路径配置已变动，之前锁定的样本已失效，请重新模拟检验并锁定"
            )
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

    def _on_run_clicked(self) -> None:
        self.run_simulation()

    def run_simulation(self) -> SemSimulationResult | None:
        entries, info, sem_cfg = self._context_provider()
        n = int(self.sample_spin.value())
        raw_seed = self.seed_edit.text().strip()
        fixed_seed = int(raw_seed) if raw_seed.isdigit() else None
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
        self.report_widget.render_result(result, sem_cfg)
        self.refresh_lock_status()
        return result

    def _on_toggle_lock(self) -> None:
        entries, info, sem_cfg = self._context_provider()
        if sem_cfg.locked_seed is not None and sem_cfg.locked_sample_count > 0:
            current_sig = compute_sem_signature(sem_cfg, entries, info, sem_cfg.locked_sample_count)
            if current_sig == sem_cfg.locked_signature:
                self.lockChanged.emit(None, 0, "")
                self.refresh_lock_status()
                return
        if self._last_result is None:
            self._toast("请先执行一次模拟检验")
            return
        self.lockChanged.emit(
            self._last_result.seed,
            self._last_result.sample_count,
            self._last_result.signature,
        )
        self.refresh_lock_status()
        self._toast(
            f"已锁定样本（N={self._last_result.sample_count}，Seed={self._last_result.seed}）",
            "success",
        )

    def _on_export(self, fmt: str) -> None:
        if self._last_result is None:
            self._toast("请先执行一次模拟检验")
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
            self, "导出 SEM 模拟数据与诊断 (Excel)", "sem_simulated_data.xlsx", "Excel Files (*.xlsx)"
        )
        if not path:
            return
        export_sem_simulation_excel(self._last_result, path)
        self._toast(f"已导出 Excel：{path}", "success")


__all__ = ["SemDiagnosticsPanel", "SemDiagnosticsReportWidget"]
