from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import QSizePolicy, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    CompactDoubleSpinBox,
    FlowLayout,
    FluentIcon,
    InfoBarPosition,
    LineEdit,
    PillPushButton,
    PushButton,
    SimpleCardWidget,
    SmoothScrollArea,
    StrongBodyLabel,
    ToolButton,
)

from software.core.psychometrics.sem_spec import (
    MEAN_PRESET_CENTER,
    MEAN_PRESET_CUSTOM,
    MEAN_PRESET_HIGH,
    MEAN_PRESET_LOW,
    DimensionSemConfig,
    ModerationSpec,
    SemConfig,
    StructuralPathSpec,
    detect_mediation_chains,
    topological_sort_dimensions,
)
from software.ui.helpers.message_bar import InfoBar
from software.ui.helpers.theme_style import (
    apply_accent_text_color,
    apply_muted_text_color,
    apply_transparent_scroll_area,
    apply_transparent_surface,
)
from software.ui.pages.workbench.shared.layout_helpers import (
    hbox,
    make_button,
    vbox,
)

from .sem_path_canvas import SemPathCanvas

_MEAN_PRESET_ITEMS: tuple[tuple[str, str], ...] = (
    (MEAN_PRESET_HIGH, "偏高 (正向)"),
    (MEAN_PRESET_CENTER, "居中"),
    (MEAN_PRESET_LOW, "偏低 (负向)"),
    (MEAN_PRESET_CUSTOM, "自定义均值"),
)


class SemConfigPanel(QWidget):
    """Model structure editor in Strategy -> Dimension Grouping (dimension means, paths, moderations)."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sem_config = SemConfig()
        self._dimensions: list[str] = []
        self._dimension_item_counts: dict[str, int] = {}
        self._loading = False
        self._selected_path_source: str | None = None
        self._selected_mod_edge: tuple[str, str] | None = None
        self._path_pills: dict[str, PillPushButton] = {}
        self._mod_edge_pills: dict[tuple[str, str], PillPushButton] = {}
        self._mod_w_pills: dict[str, PillPushButton] = {}
        apply_transparent_surface(self)
        self._build_ui()
        self._render_all()

    def _build_ui(self) -> None:
        self.scroll_area = SmoothScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        apply_transparent_scroll_area(self.scroll_area)

        self.host = QWidget(self.scroll_area)
        apply_transparent_surface(self.host)
        self.host_layout = vbox(self.host, margins=(0, 0, 4, 8), spacing=12)
        self.scroll_area.setWidget(self.host)

        self._build_hint_card()
        self._build_dimensions_card()
        self._build_structure_card()
        self.host_layout.addStretch(1)

        vbox(self, margins=0, spacing=0, items=((self.scroll_area, 1),))

    def _build_hint_card(self) -> None:
        self.hint_card = SimpleCardWidget(self.host)
        title = StrongBodyLabel("模型结构定义（均值倾向、路径与调节）", self.hint_card)
        subtitle = CaptionLabel(
            "在此设置各维度量表得分倾向与潜在变量因果路径；"
            "信效度模式切换（基础 α / PLS-SEM 区间 / CB-SEM 区间）、目标指标区间、试算检验与样本锁定"
            "请在「运行设置 → 提升问卷信度与效度」中统一配置。",
            self.hint_card,
        )
        subtitle.setWordWrap(True)
        apply_muted_text_color(subtitle, subtle=True)
        vbox(
            self.hint_card,
            margins=(16, 12, 16, 12),
            spacing=4,
            items=(title, subtitle),
        )
        self.host_layout.addWidget(self.hint_card)

    def _build_dimensions_card(self) -> None:
        self.dim_card = SimpleCardWidget(self.host)
        header = StrongBodyLabel("分维度均值倾向与离散度", self.dim_card)
        desc = CaptionLabel(
            "可为每个维度独立设置李克特得分的均值倾向与标准差（例如正向体验设为偏高、技术焦虑设为偏低）",
            self.dim_card,
        )
        desc.setWordWrap(True)
        apply_muted_text_color(desc, subtle=True)

        self.dim_rows_host = QWidget(self.dim_card)
        apply_transparent_surface(self.dim_rows_host)
        self.dim_rows_layout = vbox(self.dim_rows_host, margins=0, spacing=8)

        vbox(
            self.dim_card,
            margins=(16, 14, 16, 14),
            spacing=10,
            items=(header, desc, self.dim_rows_host),
        )
        self.host_layout.addWidget(self.dim_card)

    def _build_structure_card(self) -> None:
        self.struct_card = SimpleCardWidget(self.host)
        header = StrongBodyLabel("结构路径与中介 / 调节效应（点选建路径）", self.struct_card)
        desc = CaptionLabel(
            "直接依次点选两个维度（可在关系图或下方胶囊上点选）建立 X → Y 路径，连点 X→M 与 M→Y 自动识别中介链；"
            "理想参考：路径 |β| 弱 0.10-0.20 / 中 0.25-0.45 / 强 ≥ 0.50，调节 |\u03b3| 常见 0.15-0.30",
            self.struct_card,
        )
        desc.setWordWrap(True)
        apply_muted_text_color(desc, subtle=True)

        self.path_canvas = SemPathCanvas(self.struct_card)
        self.path_canvas.nodeClicked.connect(self._on_path_dimension_clicked)
        self.path_canvas.edgeClicked.connect(self._on_canvas_edge_clicked)

        self.path_beta_spin = CompactDoubleSpinBox(self.struct_card)
        self.path_beta_spin.setRange(-0.85, 0.85)
        self.path_beta_spin.setSingleStep(0.05)
        self.path_beta_spin.setDecimals(2)
        self.path_beta_spin.setValue(0.35)
        self.path_beta_spin.setFixedWidth(112)
        self.path_beta_spin.valueChanged.connect(lambda _v: self._update_path_pick_hint())

        beta_presets = QWidget(self.struct_card)
        apply_transparent_surface(beta_presets)
        preset_items: list[Any] = []
        for text, val in (("弱 +0.20", 0.20), ("中 +0.35", 0.35), ("强 +0.50", 0.50), ("负 -0.30", -0.30)):
            btn = make_button(
                text,
                beta_presets,
                cls=PushButton,
                on_click=lambda _c=False, v=val: self.path_beta_spin.setValue(v),
            )
            btn.setFixedHeight(28)
            preset_items.append(btn)
        hbox(beta_presets, margins=0, spacing=6, items=tuple(preset_items))

        self.cancel_source_btn = make_button(
            "取消起点",
            self.struct_card,
            cls=PushButton,
            on_click=self._on_cancel_path_source,
        )
        self.cancel_source_btn.setFixedHeight(28)
        self.cancel_source_btn.hide()

        self.path_pick_hint = CaptionLabel("", self.struct_card)
        self.path_pick_hint.setWordWrap(True)
        apply_accent_text_color(self.path_pick_hint)

        self.path_pills_host = QWidget(self.struct_card)
        apply_transparent_surface(self.path_pills_host)
        self.path_pills_layout = FlowLayout(self.path_pills_host, needAni=False)
        self.path_pills_layout.setContentsMargins(0, 2, 0, 2)
        self.path_pills_layout.setHorizontalSpacing(8)
        self.path_pills_layout.setVerticalSpacing(8)

        self.paths_list_host = QWidget(self.struct_card)
        apply_transparent_surface(self.paths_list_host)
        self.paths_list_layout = vbox(self.paths_list_host, margins=0, spacing=6)

        self.mediation_summary_label = CaptionLabel("", self.struct_card)
        self.mediation_summary_label.setWordWrap(True)
        apply_accent_text_color(self.mediation_summary_label)

        mod_title = StrongBodyLabel("调节效应点选（先点主路径 X → Y，再点调节变量 W）", self.struct_card)
        self.mod_beta_spin = CompactDoubleSpinBox(self.struct_card)
        self.mod_beta_spin.setRange(-0.60, 0.60)
        self.mod_beta_spin.setSingleStep(0.05)
        self.mod_beta_spin.setDecimals(2)
        self.mod_beta_spin.setValue(0.20)
        self.mod_beta_spin.setFixedWidth(112)
        self.mod_beta_spin.valueChanged.connect(lambda _v: self._update_mod_pick_hint())

        mod_presets = QWidget(self.struct_card)
        apply_transparent_surface(mod_presets)
        mod_preset_items: list[Any] = []
        for text, val in (("正向 +0.20", 0.20), ("负向 -0.20", -0.20)):
            btn = make_button(
                text,
                mod_presets,
                cls=PushButton,
                on_click=lambda _c=False, v=val: self.mod_beta_spin.setValue(v),
            )
            btn.setFixedHeight(28)
            mod_preset_items.append(btn)
        hbox(mod_presets, margins=0, spacing=6, items=tuple(mod_preset_items))

        self.mod_pick_hint = CaptionLabel("", self.struct_card)
        self.mod_pick_hint.setWordWrap(True)
        apply_muted_text_color(self.mod_pick_hint)

        self.mod_edge_pills_host = QWidget(self.struct_card)
        apply_transparent_surface(self.mod_edge_pills_host)
        self.mod_edge_pills_layout = FlowLayout(self.mod_edge_pills_host, needAni=False)
        self.mod_edge_pills_layout.setContentsMargins(0, 2, 0, 2)
        self.mod_edge_pills_layout.setHorizontalSpacing(8)
        self.mod_edge_pills_layout.setVerticalSpacing(8)

        self.mod_w_pills_host = QWidget(self.struct_card)
        apply_transparent_surface(self.mod_w_pills_host)
        self.mod_w_pills_layout = FlowLayout(self.mod_w_pills_host, needAni=False)
        self.mod_w_pills_layout.setContentsMargins(0, 2, 0, 2)
        self.mod_w_pills_layout.setHorizontalSpacing(8)
        self.mod_w_pills_layout.setVerticalSpacing(8)

        self.mods_list_host = QWidget(self.struct_card)
        apply_transparent_surface(self.mods_list_host)
        self.mods_list_layout = vbox(self.mods_list_host, margins=0, spacing=6)

        align_v = Qt.AlignmentFlag.AlignVCenter
        vbox(
            self.struct_card,
            margins=(16, 14, 16, 14),
            spacing=10,
            items=(
                header,
                desc,
                self.path_canvas,
                hbox(
                    margins=0,
                    spacing=8,
                    items=(
                        (CaptionLabel("新建路径目标 β", self.struct_card), 0, align_v),
                        (self.path_beta_spin, 0, align_v),
                        (beta_presets, 0, align_v),
                        None,
                        (self.cancel_source_btn, 0, align_v),
                    ),
                ),
                self.path_pick_hint,
                self.path_pills_host,
                self.paths_list_host,
                self.mediation_summary_label,
                hbox(
                    margins=(0, 6, 0, 0),
                    spacing=8,
                    items=(
                        (mod_title, 1, align_v),
                        (CaptionLabel("目标 \u03b3", self.struct_card), 0, align_v),
                        (self.mod_beta_spin, 0, align_v),
                        (mod_presets, 0, align_v),
                    ),
                ),
                self.mod_pick_hint,
                self.mod_edge_pills_host,
                self.mod_w_pills_host,
                self.mods_list_host,
            ),
        )
        self.host_layout.addWidget(self.struct_card)

    def _toast(self, message: str, level: str = "warning") -> None:
        fn = InfoBar.error if level == "error" else InfoBar.warning
        fn(
            "",
            message,
            parent=self.window() or self,
            position=InfoBarPosition.TOP,
            duration=2600,
        )

    def set_context(
        self,
        sem_config: SemConfig,
        dimensions: Sequence[str],
        dimension_item_counts: dict[str, int],
    ) -> None:
        self._sem_config = SemConfig.from_dict(sem_config.to_dict())
        self._dimensions = list(dimensions)
        self._dimension_item_counts = dict(dimension_item_counts)
        self._render_all()

    def get_sem_config(self) -> SemConfig:
        return SemConfig.from_dict(self._sem_config.to_dict())

    def _emit_changed(self) -> None:
        if self._loading:
            return
        self.changed.emit()

    def _render_all(self) -> None:
        self._loading = True
        try:
            self._render_dimension_rows()
            self._render_structure_section()
        finally:
            self._loading = False

    @staticmethod
    def _clear_layout(layout: Any) -> None:
        while layout.count():
            item = layout.takeAt(0)
            if item is None:
                continue
            widget = item if isinstance(item, QWidget) else item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

    def _render_dimension_rows(self) -> None:
        self._clear_layout(self.dim_rows_layout)
        if not self._dimensions:
            hint = CaptionLabel("请先在「1. 题目分组」中新建维度并勾选量表题", self.dim_rows_host)
            apply_muted_text_color(hint, subtle=True)
            self.dim_rows_layout.addWidget(hint)
            return

        for dim in self._dimensions:
            cfg = self._sem_config.dimension_settings.get(dim) or DimensionSemConfig()
            card = CardWidget(self.dim_rows_host)
            item_cnt = self._dimension_item_counts.get(dim, 0)
            count_note = f"{item_cnt} 题" + ("（建议≥3题）" if item_cnt < 3 else "")
            name_lbl = BodyLabel(f"{dim}  ({count_note})", card)
            name_lbl.setMinimumWidth(160)

            preset_combo = ComboBox(card)
            preset_combo.setFixedWidth(152)
            for key, text in _MEAN_PRESET_ITEMS:
                preset_combo.addItem(text, userData=key)
            if (found := preset_combo.findData(cfg.mean_preset)) >= 0:
                preset_combo.setCurrentIndex(found)

            mean_edit = LineEdit(card)
            mean_edit.setFixedWidth(74)
            mean_edit.setPlaceholderText("目标均值")
            mean_edit.setValidator(QDoubleValidator(1.0, 10.0, 2, mean_edit))
            if cfg.target_mean is not None:
                mean_edit.setText(f"{cfg.target_mean:.2f}")
            mean_edit.setVisible(cfg.mean_preset == MEAN_PRESET_CUSTOM)

            sd_spin = CompactDoubleSpinBox(card)
            sd_spin.setRange(0.35, 2.50)
            sd_spin.setSingleStep(0.05)
            sd_spin.setDecimals(2)
            sd_spin.setValue(cfg.target_sd)
            sd_spin.setFixedWidth(104)

            def _commit_dim(
                _v: Any = None,
                d_name: str = dim,
                p_combo: ComboBox = preset_combo,
                m_edit: LineEdit = mean_edit,
                s_spin: CompactDoubleSpinBox = sd_spin,
            ) -> None:
                preset_key = str(p_combo.currentData() or MEAN_PRESET_HIGH)
                m_edit.setVisible(preset_key == MEAN_PRESET_CUSTOM)
                prev = self._sem_config.dimension_settings.get(d_name) or DimensionSemConfig()
                self._sem_config.dimension_settings[d_name] = DimensionSemConfig.from_dict(
                    {
                        "mean_preset": preset_key,
                        "target_mean": m_edit.text().strip() or None,
                        "target_sd": float(s_spin.value()),
                        "alpha_min": prev.alpha_min,
                        "cr_min": prev.cr_min,
                        "ave_min": prev.ave_min,
                        "loading_min": prev.loading_min,
                    }
                )
                self._emit_changed()

            preset_combo.currentIndexChanged.connect(_commit_dim)
            mean_edit.editingFinished.connect(_commit_dim)
            sd_spin.valueChanged.connect(_commit_dim)

            align_v = Qt.AlignmentFlag.AlignVCenter
            hbox(
                card,
                margins=(14, 8, 14, 8),
                spacing=10,
                items=(
                    (name_lbl, 1, align_v),
                    (CaptionLabel("得分倾向", card), 0, align_v),
                    (preset_combo, 0, align_v),
                    (mean_edit, 0, align_v),
                    (CaptionLabel("标准差 SD", card), 0, align_v),
                    (sd_spin, 0, align_v),
                ),
            )
            self.dim_rows_layout.addWidget(card)

    def _render_structure_section(self) -> None:
        if self._selected_path_source not in self._dimensions:
            self._selected_path_source = None
        valid_edges = {(p.source, p.target) for p in self._sem_config.paths if p.enabled}
        if self._selected_mod_edge not in valid_edges:
            self._selected_mod_edge = (
                (self._sem_config.paths[0].source, self._sem_config.paths[0].target)
                if self._sem_config.paths
                else None
            )
        self._render_path_pills()
        self._render_paths_list()
        self._render_moderation_pickers()
        self._render_moderations_list()
        self._refresh_path_canvas()

    def _refresh_path_canvas(self) -> None:
        self.path_canvas.set_graph(
            self._dimensions,
            self._sem_config.paths,
            self._sem_config.moderations,
            selected_source=self._selected_path_source,
            selected_edge=self._selected_mod_edge,
        )

    def _update_path_pick_hint(self) -> None:
        beta = float(self.path_beta_spin.value())
        if len(self._dimensions) < 2:
            self.path_pick_hint.setText("至少需要 2 个维度才可建立结构路径，请先在「1. 题目分组」中新建维度")
            self.cancel_source_btn.hide()
            return
        if self._selected_path_source:
            self.path_pick_hint.setText(
                f"第 2 步：已选起点「{self._selected_path_source}」，点击下方目标维度（或上方节点）"
                f"即建立「{self._selected_path_source} → 目标（β={beta:+.2f}）」"
            )
            self.cancel_source_btn.show()
        else:
            self.path_pick_hint.setText("第 1 步：点选任意维度作为路径起点（X），再点目标维度（Y）即可连线")
            self.cancel_source_btn.hide()

    def _render_path_pills(self) -> None:
        self._clear_layout(self.path_pills_layout)
        self._path_pills.clear()
        self._update_path_pick_hint()
        if not self._dimensions:
            return

        outgoing_targets = {
            p.target
            for p in self._sem_config.paths
            if self._selected_path_source and p.source == self._selected_path_source
        }
        for dim in self._dimensions:
            is_src = dim == self._selected_path_source
            if is_src:
                label = f"起点：{dim}"
            elif dim in outgoing_targets:
                label = f"✓ {dim}"
            else:
                label = dim
            pill = PillPushButton(label, self.path_pills_host)
            pill.setCheckable(True)
            pill.setChecked(is_src)
            pill.setFixedHeight(32)
            pill.setToolTip(
                "点击取消当前起点"
                if is_src
                else (
                    f"点击更新或连线 {self._selected_path_source} → {dim}"
                    if self._selected_path_source
                    else f"点击选择「{dim}」作为路径起点"
                )
            )
            pill.clicked.connect(lambda _c=False, d=dim: self._on_path_dimension_clicked(d))
            self._path_pills[dim] = pill
            self.path_pills_layout.addWidget(pill)

    def _on_cancel_path_source(self) -> None:
        self._selected_path_source = None
        self._render_path_pills()
        self._refresh_path_canvas()

    def _on_path_dimension_clicked(self, dim: str) -> None:
        if dim not in self._dimensions:
            return
        if self._selected_path_source is None:
            self._selected_path_source = dim
            self._render_path_pills()
            self._refresh_path_canvas()
            return
        if self._selected_path_source == dim:
            self._selected_path_source = None
            self._render_path_pills()
            self._refresh_path_canvas()
            return

        src, dst = self._selected_path_source, dim
        if self._add_or_update_path(src, dst, float(self.path_beta_spin.value())):
            self._selected_path_source = None
            self._selected_mod_edge = (src, dst)
            self._render_structure_section()
            self._emit_changed()
        else:
            self._render_path_pills()

    def _on_canvas_edge_clicked(self, src: str, dst: str) -> None:
        self._selected_mod_edge = (src, dst)
        self._render_moderation_pickers()
        self._refresh_path_canvas()

    def _add_or_update_path(self, src: str, dst: str, beta: float) -> bool:
        if not src or not dst or src == dst:
            self._toast("源维度和目标维度不能相同")
            return False
        if abs(beta) < 0.05:
            self._toast("目标路径系数 |β| 建议不小于 0.05")
            return False
        new_paths = [
            p for p in self._sem_config.paths if not (p.source == src and p.target == dst)
        ]
        new_paths.append(StructuralPathSpec(source=src, target=dst, beta=beta))
        _, has_cycle, cycle_dims = topological_sort_dimensions(
            self._dimensions, new_paths, self._sem_config.moderations
        )
        if has_cycle:
            self._toast(f"添加该路径会形成环路（{'、'.join(cycle_dims)}），已阻止")
            return False
        self._sem_config.paths = new_paths
        return True

    def _render_paths_list(self) -> None:
        self._clear_layout(self.paths_list_layout)
        if not self._sem_config.paths:
            hint = CaptionLabel("尚未建立结构路径（点选上方两个维度即可连线）", self.paths_list_host)
            apply_muted_text_color(hint, subtle=True)
            self.paths_list_layout.addWidget(hint)
        else:
            align_v = Qt.AlignmentFlag.AlignVCenter
            for idx, path in enumerate(self._sem_config.paths):
                row_card = CardWidget(self.paths_list_host)
                direction = "正向" if path.beta >= 0 else "负向"
                lbl = BodyLabel(f"{path.source}  →  {path.target}（{direction}）", row_card)
                lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

                beta_spin = CompactDoubleSpinBox(row_card)
                beta_spin.setRange(-0.85, 0.85)
                beta_spin.setSingleStep(0.05)
                beta_spin.setDecimals(2)
                beta_spin.setValue(path.beta)
                beta_spin.setFixedWidth(112)
                beta_spin.valueChanged.connect(
                    lambda val, i=idx: self._on_path_beta_edited(i, float(val))
                )

                mod_pick_btn = make_button(
                    "加调节",
                    row_card,
                    cls=PushButton,
                    on_click=lambda _c=False, s=path.source, t=path.target: self._on_canvas_edge_clicked(
                        s, t
                    ),
                )
                mod_pick_btn.setFixedHeight(28)

                del_btn = ToolButton(FluentIcon.DELETE, row_card)
                del_btn.setFixedSize(28, 28)
                del_btn.setToolTip("删除路径")
                del_btn.clicked.connect(lambda _c=False, i=idx: self._on_delete_path(i))
                hbox(
                    row_card,
                    margins=(12, 6, 10, 6),
                    spacing=8,
                    items=(
                        (lbl, 1, align_v),
                        (CaptionLabel("β", row_card), 0, align_v),
                        (beta_spin, 0, align_v),
                        (mod_pick_btn, 0, align_v),
                        (del_btn, 0, align_v),
                    ),
                )
                self.paths_list_layout.addWidget(row_card)

        _, has_cycle, cycle_dims = topological_sort_dimensions(
            self._dimensions, self._sem_config.paths, self._sem_config.moderations
        )
        chains = detect_mediation_chains(self._sem_config.paths)
        if has_cycle:
            self.mediation_summary_label.setText(
                f"警告：当前结构路径存在环路（涉及 {'、'.join(cycle_dims)}），请删除成环路径"
            )
        elif chains:
            summary = "；".join(
                f"{x} → {m} → {y}（{'部分中介' if has_direct else '完全中介'}）"
                for x, m, y, has_direct in chains
            )
            self.mediation_summary_label.setText(f"已自动识别中介链：{summary}")
        else:
            self.mediation_summary_label.setText("")

    def _on_path_beta_edited(self, index: int, value: float) -> None:
        if self._loading or not (0 <= index < len(self._sem_config.paths)):
            return
        if abs(value) < 0.05:
            return
        self._sem_config.paths[index].beta = value
        self._refresh_path_canvas()
        self._emit_changed()

    def _on_delete_path(self, index: int) -> None:
        if 0 <= index < len(self._sem_config.paths):
            self._sem_config.paths.pop(index)
            self._render_structure_section()
            self._emit_changed()

    def _update_mod_pick_hint(self) -> None:
        gamma = float(self.mod_beta_spin.value())
        if not self._sem_config.paths or len(self._dimensions) < 3:
            self.mod_pick_hint.setText("建立至少 1 条主路径且拥有 ≥ 3 个维度后，可在此点选主路径并点击调节变量 W")
            return
        if self._selected_mod_edge:
            x, y = self._selected_mod_edge
            self.mod_pick_hint.setText(
                f"已选主路径「{x} → {y}」，点击下方任意调节变量 W 胶囊即可添加/移除调节效应（\u03b3={gamma:+.2f}）"
            )
        else:
            self.mod_pick_hint.setText("请先点选下方一条主路径（或在上方关系图点击连线），再点选调节变量 W")

    def _render_moderation_pickers(self) -> None:
        self._clear_layout(self.mod_edge_pills_layout)
        self._clear_layout(self.mod_w_pills_layout)
        self._mod_edge_pills.clear()
        self._mod_w_pills.clear()
        self._update_mod_pick_hint()

        if not self._sem_config.paths or len(self._dimensions) < 3:
            self.mod_edge_pills_host.hide()
            self.mod_w_pills_host.hide()
            return

        self.mod_edge_pills_host.show()
        for path in self._sem_config.paths:
            key = (path.source, path.target)
            is_sel = self._selected_mod_edge == key
            pill = PillPushButton(f"{path.source} → {path.target}", self.mod_edge_pills_host)
            pill.setCheckable(True)
            pill.setChecked(is_sel)
            pill.setFixedHeight(30)
            pill.clicked.connect(
                lambda _c=False, s=path.source, t=path.target: self._on_canvas_edge_clicked(s, t)
            )
            self._mod_edge_pills[key] = pill
            self.mod_edge_pills_layout.addWidget(pill)

        if self._selected_mod_edge is None:
            self.mod_w_pills_host.hide()
            return

        x, y = self._selected_mod_edge
        candidates = [d for d in self._dimensions if d not in {x, y}]
        if not candidates:
            self.mod_w_pills_host.hide()
            return

        self.mod_w_pills_host.show()
        active_ws = {
            m.moderator for m in self._sem_config.moderations if m.predictor == x and m.outcome == y
        }
        for w_dim in candidates:
            has_mod = w_dim in active_ws
            pill = PillPushButton(
                f"✓ 调节变量：{w_dim}" if has_mod else f"+ 调节变量：{w_dim}",
                self.mod_w_pills_host,
            )
            pill.setCheckable(True)
            pill.setChecked(has_mod)
            pill.setFixedHeight(30)
            pill.clicked.connect(lambda _c=False, w=w_dim: self._on_mod_w_clicked(w))
            self._mod_w_pills[w_dim] = pill
            self.mod_w_pills_layout.addWidget(pill)

    def _on_mod_w_clicked(self, moderator: str) -> None:
        if self._selected_mod_edge is None:
            return
        pred, out = self._selected_mod_edge
        existing_idx = next(
            (
                i
                for i, m in enumerate(self._sem_config.moderations)
                if m.predictor == pred and m.moderator == moderator and m.outcome == out
            ),
            None,
        )
        if existing_idx is not None:
            self._sem_config.moderations.pop(existing_idx)
            self._render_structure_section()
            self._emit_changed()
            return

        beta = float(self.mod_beta_spin.value())
        if abs(beta) < 0.05:
            self._toast("交互项强度 |\u03b3| 建议不小于 0.05")
            self._render_moderation_pickers()
            return
        new_mods = [
            *self._sem_config.moderations,
            ModerationSpec(predictor=pred, moderator=moderator, outcome=out, beta=beta),
        ]
        _, has_cycle, cycle_dims = topological_sort_dimensions(
            self._dimensions, self._sem_config.paths, new_mods
        )
        if has_cycle:
            self._toast(f"添加该调节项会形成环路（{'、'.join(cycle_dims)}），已阻止")
            self._render_moderation_pickers()
            return
        self._sem_config.moderations = new_mods
        self._render_structure_section()
        self._emit_changed()

    def _render_moderations_list(self) -> None:
        self._clear_layout(self.mods_list_layout)
        if not self._sem_config.moderations:
            hint = CaptionLabel("尚未配置调节效应", self.mods_list_host)
            apply_muted_text_color(hint, subtle=True)
            self.mods_list_layout.addWidget(hint)
            return

        align_v = Qt.AlignmentFlag.AlignVCenter
        for idx, mod in enumerate(self._sem_config.moderations):
            row_card = CardWidget(self.mods_list_host)
            direction = "正向强化" if mod.beta >= 0 else "负向削弱"
            lbl = BodyLabel(
                f"「{mod.moderator}」调节 「{mod.predictor} → {mod.outcome}」（{direction}）",
                row_card,
            )
            lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

            gamma_spin = CompactDoubleSpinBox(row_card)
            gamma_spin.setRange(-0.60, 0.60)
            gamma_spin.setSingleStep(0.05)
            gamma_spin.setDecimals(2)
            gamma_spin.setValue(mod.beta)
            gamma_spin.setFixedWidth(112)
            gamma_spin.valueChanged.connect(
                lambda val, i=idx: self._on_mod_beta_edited(i, float(val))
            )

            del_btn = ToolButton(FluentIcon.DELETE, row_card)
            del_btn.setFixedSize(28, 28)
            del_btn.setToolTip("删除调节效应")
            del_btn.clicked.connect(lambda _c=False, i=idx: self._on_delete_moderation(i))
            hbox(
                row_card,
                margins=(12, 6, 10, 6),
                spacing=8,
                items=(
                    (lbl, 1, align_v),
                    (CaptionLabel("\u03b3", row_card), 0, align_v),
                    (gamma_spin, 0, align_v),
                    (del_btn, 0, align_v),
                ),
            )
            self.mods_list_layout.addWidget(row_card)

    def _on_mod_beta_edited(self, index: int, value: float) -> None:
        if self._loading or not (0 <= index < len(self._sem_config.moderations)):
            return
        if abs(value) < 0.05:
            return
        self._sem_config.moderations[index].beta = value
        self._refresh_path_canvas()
        self._emit_changed()

    def _on_delete_moderation(self, index: int) -> None:
        if 0 <= index < len(self._sem_config.moderations):
            self._sem_config.moderations.pop(index)
            self._render_structure_section()
            self._emit_changed()


__all__ = ["SemConfigPanel"]
