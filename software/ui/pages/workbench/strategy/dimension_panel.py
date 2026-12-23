from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import QPoint, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import QListWidgetItem, QSizePolicy, QStackedWidget, QWidget
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ComboBox,
    FluentIcon,
    InfoBadge,
    InfoBarPosition,
    ListWidget,
    MenuAnimationType,
    MessageBox,
    MessageBoxBase,
    PushButton,
    RoundMenu,
    SearchLineEdit,
    SegmentedWidget,
    SimpleCardWidget,
    SmoothScrollArea,
    SubtitleLabel,
    TogglePushButton,
    ToolButton,
)
from surveycore.core.questions.config import QuestionEntry
from surveycore.providers.contracts import (
    SurveyQuestionMeta,
    ensure_survey_question_meta,
    ensure_survey_question_metas,
)

from software.app.config import DIMENSION_UNGROUPED
from software.core.psychometrics.ordinal import extract_option_texts
from software.core.psychometrics.sem_spec import SemConfig
from software.ui.helpers.message_bar import InfoBar
from software.ui.helpers.qfluent_compat import QFluentCompat
from software.ui.helpers.theme_style import (
    apply_accent_text_color,
    apply_muted_text_color,
    apply_transparent_scroll_area,
    apply_transparent_stacked_widget,
    apply_transparent_surface,
)
from software.ui.pages.workbench.shared.layout_helpers import (
    hbox,
    make_button,
    make_line_edit,
    vbox,
)

from .sem_config_panel import SemConfigPanel
from .utils import (
    entry_dimension_label,
    matches_dimension_search,
    normalize_dimension_name,
    normalize_question_type_code,
    question_can_manually_group,
    question_supports_dimension_grouping,
    sanitize_dimension_groups,
    summarize_bias,
    summarize_option_preview,
    to_int,
)

_GROUP_ALL = "__all_dimension_questions__"
_FILTER_AUTO = "auto"
_FILTER_SCALE_SCORE = "scale_score"
_FILTER_MATRIX = "matrix"
_FILTER_ORDINAL_SINGLE = "ordinal_single"
_FILTER_DROPDOWN = "dropdown"
_FILTER_ALL_SINGLE = "all_single"

_TYPE_FILTER_OPTIONS: tuple[tuple[str, str], ...] = (
    (_FILTER_AUTO, "全部可分组"),
    (_FILTER_SCALE_SCORE, "量表与评价"),
    (_FILTER_MATRIX, "矩阵题"),
    (_FILTER_ORDINAL_SINGLE, "量表/连续单选"),
    (_FILTER_DROPDOWN, "下拉题"),
    (_FILTER_ALL_SINGLE, "包含全部单选"),
)


class DimensionNameDialog(MessageBoxBase):
    def __init__(
        self, title: str, confirm_text: str, initial_value: str = "", parent: QWidget | None = None
    ) -> None:
        resolved_parent = QFluentCompat.mask_parent(parent)
        super().__init__(resolved_parent)
        self._fallback_parent = resolved_parent if resolved_parent is not parent else None
        if self._fallback_parent is not None:
            self.destroyed.connect(self._fallback_parent.deleteLater)
        self.setWindowTitle(title)
        self._value = ""
        self.widget.setFixedWidth(440)

        self.titleLabel = SubtitleLabel(title, self.widget)
        self.name_edit = make_line_edit(self.widget, text=initial_value, placeholder="输入维度名称")
        self.name_edit.returnPressed.connect(self.yesButton.click)
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.name_edit)

        self.yesButton.setText(confirm_text)
        self.cancelButton.setText("取消")
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def validate(self) -> bool:
        self._value = self.name_edit.text().strip()
        return True

    def get_value(self) -> str:
        return str(self._value or "").strip()


class DimensionGroupingPanel(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._entries: list[QuestionEntry] = []
        self._questions_info: list[SurveyQuestionMeta] = []
        self._question_info_map: dict[int, SurveyQuestionMeta] = {}
        self._dimension_groups: list[str] = []
        self._sem_config: SemConfig = SemConfig()
        self._active_group: str = _GROUP_ALL
        self._active_type_filter: str = _FILTER_AUTO
        self._visible_rows: list[dict[str, Any]] = []
        apply_transparent_surface(self)
        self._build_ui()
        self._bind_events()
        self._refresh_all()

    def _build_ui(self) -> None:
        self.sub_nav = SegmentedWidget(self)
        self.sub_nav.addItem(routeKey="grouping", text="1. 题目分组")
        self.sub_nav.addItem(routeKey="sem_config", text="2. 结构路径与均值")
        self.sub_nav.setFixedHeight(36)
        self.sub_nav.setStyleSheet(
            "SegmentedItem{min-width:144px; min-height:28px; padding:4px 16px;}"
        )
        self.sub_nav.setCurrentItem("grouping")

        self.sem_badge_label = CaptionLabel("", self)
        apply_accent_text_color(self.sem_badge_label)

        self.sub_stack = QStackedWidget(self)
        apply_transparent_stacked_widget(self.sub_stack)

        self.grouping_page = QWidget(self.sub_stack)
        apply_transparent_surface(self.grouping_page)

        self.group_card = SimpleCardWidget(self.grouping_page)
        self.group_card.setFixedWidth(268)

        self.name_edit = make_line_edit(self.group_card, placeholder="输入维度名，回车新建")
        self.add_btn = ToolButton(FluentIcon.ADD, self.group_card)
        self.add_btn.setFixedSize(32, 32)
        self.add_btn.setToolTip("新建维度")

        self.group_list = ListWidget(self.group_card)
        self.group_list.setSpacing(2)
        self.group_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        self.rename_btn = make_button(
            "重命名",
            self.group_card,
            icon=FluentIcon.EDIT,
            cls=PushButton,
            on_click=self._on_rename_dimension,
        )
        self.rename_btn.setFixedHeight(32)
        self.delete_btn = make_button(
            "删除",
            self.group_card,
            icon=FluentIcon.DELETE,
            cls=PushButton,
            on_click=self._on_delete_dimension,
        )
        self.delete_btn.setFixedHeight(32)

        vbox(
            self.group_card,
            margins=(14, 14, 14, 14),
            spacing=10,
            items=(
                hbox(margins=0, spacing=6, items=((self.name_edit, 1), self.add_btn)),
                (self.group_list, 1),
                hbox(margins=0, spacing=8, items=((self.rename_btn, 1), (self.delete_btn, 1))),
            ),
        )

        self.questions_card = SimpleCardWidget(self.grouping_page)

        self.search_edit = SearchLineEdit(self.questions_card)
        self.search_edit.setPlaceholderText("搜索题号/范围(如 Q5、5-10)、题干、选项或题型")

        self.type_filter_combo = ComboBox(self.questions_card)
        self.type_filter_combo.setFixedWidth(136)
        for key, label in _TYPE_FILTER_OPTIONS:
            self.type_filter_combo.addItem(label, userData=key)
        self.type_filter_combo.setCurrentIndex(0)

        self.mode_hint_label = CaptionLabel("", self.questions_card)
        apply_muted_text_color(self.mode_hint_label)

        self.select_visible_btn = make_button(
            "全选当前",
            self.questions_card,
            cls=PushButton,
            on_click=self._on_select_visible_questions,
        )
        self.select_visible_btn.setFixedHeight(26)
        self.clear_visible_btn = make_button(
            "移出当前",
            self.questions_card,
            cls=PushButton,
            on_click=self._on_clear_visible_questions,
        )
        self.clear_visible_btn.setFixedHeight(26)

        self.question_scroll = SmoothScrollArea(self.questions_card)
        self.question_scroll.setWidgetResizable(True)
        apply_transparent_scroll_area(self.question_scroll)

        self.question_container = QWidget(self.question_scroll)
        apply_transparent_surface(self.question_container)
        self.question_layout = vbox(self.question_container, margins=(0, 0, 4, 0), spacing=8)
        self.question_scroll.setWidget(self.question_container)

        align_v = Qt.AlignmentFlag.AlignVCenter
        vbox(
            self.questions_card,
            margins=(16, 14, 16, 14),
            spacing=10,
            items=(
                hbox(
                    margins=0,
                    spacing=8,
                    items=((self.search_edit, 1), (self.type_filter_combo, 0, align_v)),
                ),
                hbox(
                    margins=0,
                    spacing=8,
                    items=(
                        (self.mode_hint_label, 1, align_v),
                        (self.select_visible_btn, 0, align_v),
                        (self.clear_visible_btn, 0, align_v),
                    ),
                ),
                (self.question_scroll, 1),
            ),
        )

        hbox(
            self.grouping_page,
            margins=0,
            spacing=12,
            items=(self.group_card, (self.questions_card, 1)),
        )

        self.sem_config_panel = SemConfigPanel(self.sub_stack)

        self.sub_stack.addWidget(self.grouping_page)
        self.sub_stack.addWidget(self.sem_config_panel)
        self.sub_stack.setCurrentWidget(self.grouping_page)

        vbox(
            self,
            margins=0,
            spacing=10,
            items=(
                hbox(
                    margins=0,
                    spacing=10,
                    items=(self.sub_nav, (self.sem_badge_label, 0, align_v), None),
                ),
                (self.sub_stack, 1),
            ),
        )

    def _bind_events(self) -> None:
        self.sub_nav.currentItemChanged.connect(self._on_sub_nav_changed)
        self.name_edit.returnPressed.connect(self._on_add_dimension)
        self.add_btn.clicked.connect(self._on_add_dimension)
        self.group_list.currentRowChanged.connect(self._on_group_selected)
        self.group_list.customContextMenuRequested.connect(self._on_group_context_menu)
        self.search_edit.textChanged.connect(lambda _text: self._refresh_question_cards())
        self.type_filter_combo.currentIndexChanged.connect(self._on_type_filter_changed)
        self.sem_config_panel.changed.connect(self._on_sem_config_panel_changed)

    def set_entries(
        self,
        entries: Sequence[QuestionEntry],
        questions_info: Sequence[SurveyQuestionMeta] | None = None,
    ) -> None:
        self._entries = list(entries or [])
        if questions_info is not None:
            self._questions_info = ensure_survey_question_metas(questions_info or [])
            self._question_info_map = {
                q_num: info
                for info in self._questions_info
                if (q_num := to_int(info.get("num"), 0)) > 0
            }
        self._dimension_groups = sanitize_dimension_groups(self._dimension_groups, self._entries)
        self._refresh_all()

    def set_dimension_groups(self, groups: Sequence[Any]) -> None:
        self._dimension_groups = sanitize_dimension_groups(groups, self._entries)
        self._refresh_all()

    def get_dimension_groups(self) -> list[str]:
        return list(self._dimension_groups)

    def set_sem_config(
        self, raw_config: Any, *, target_sample_count: int | None = None
    ) -> None:
        _ = target_sample_count
        self._sem_config = SemConfig.from_dict(raw_config if isinstance(raw_config, dict) else None)
        self._sync_sem_subpanels()
        self._refresh_question_cards()

    def get_sem_config(self) -> dict[str, Any]:
        return self._sem_config.to_dict()

    def _on_sub_nav_changed(self, route_key: str) -> None:
        if route_key == "sem_config":
            self._sync_sem_subpanels()
            self.sub_stack.setCurrentWidget(self.sem_config_panel)
        else:
            self.sub_stack.setCurrentWidget(self.grouping_page)

    def _on_sem_config_panel_changed(self) -> None:
        updated = self.sem_config_panel.get_sem_config()
        # Preserve Run Setup ownership (enabled, paradigm, metric_ranges, lock) and reverse flags
        self._sem_config.dimension_settings = updated.dimension_settings
        self._sem_config.paths = updated.paths
        self._sem_config.moderations = updated.moderations
        self._sync_sem_badge()
        self.changed.emit()

    def _sync_sem_badge(self) -> None:
        dim_cnt = len(self._dimension_groups)
        path_cnt = len(self._sem_config.paths)
        mod_cnt = len(self._sem_config.moderations)
        parts: list[str] = []
        if self._sem_config.enabled:
            mode = "CB-SEM" if self._sem_config.paradigm == "cb_sem" else "PLS-SEM"
            parts.append(f"{mode} 已开启")
        if dim_cnt:
            parts.append(f"{dim_cnt} 维度")
        if path_cnt:
            parts.append(f"{path_cnt} 路径")
        if mod_cnt:
            parts.append(f"{mod_cnt} 调节")
        if not parts:
            self.sem_badge_label.setText("")
            return
        self.sem_badge_label.setText(" · ".join(parts) + "（信效度区间与试算在「运行设置」配置）")

    def _sync_sem_subpanels(self) -> None:
        dim_counts: dict[str, int] = {d: 0 for d in self._dimension_groups}
        for entry in self._entries:
            dim = normalize_dimension_name(getattr(entry, "dimension", None))
            if dim and dim in dim_counts:
                dim_counts[dim] += 1
        self.sem_config_panel.set_context(self._sem_config, self._dimension_groups, dim_counts)
        self._sync_sem_badge()

    def _on_reverse_toggled(self, question_num: int, checked: bool) -> None:
        rev_set = set(self._sem_config.reverse_question_nums)
        if checked:
            rev_set.add(question_num)
        else:
            rev_set.discard(question_num)
        self._sem_config.reverse_question_nums = sorted(rev_set)
        self._sync_sem_badge()
        self.changed.emit()

    def _is_custom_group(self, group_name: str) -> bool:
        return group_name not in {_GROUP_ALL, DIMENSION_UNGROUPED}

    def _toast(self, message: str, level: str = "warning") -> None:
        if level == "success":
            return
        fn = InfoBar.error if level == "error" else InfoBar.warning
        fn(
            "",
            message,
            parent=self.window() or self,
            position=InfoBarPosition.TOP,
            duration=2600 if level == "error" else 2200,
        )

    def _commit_dimension_change(self) -> None:
        self._dimension_groups = sanitize_dimension_groups(self._dimension_groups, self._entries)
        self._refresh_all()
        self.changed.emit()

    def _restore_question_scroll(self, value: int) -> None:
        sb = self.question_scroll.verticalScrollBar()
        clamped = max(0, min(int(value), sb.maximum()))
        sb.setValue(clamped)
        delegate = getattr(self.question_scroll, "delegate", None)
        v_bar = getattr(delegate, "vScrollBar", None)
        if v_bar is not None and hasattr(v_bar, "setValue"):
            with contextlib.suppress(TypeError):
                v_bar.setValue(clamped)

    def _refresh_group_list_only(self) -> list[dict[str, Any]]:
        valid_groups = {_GROUP_ALL, DIMENSION_UNGROUPED, *self._dimension_groups}
        if self._active_group not in valid_groups:
            self._active_group = _GROUP_ALL

        all_rows = self._build_question_rows()
        counts: dict[str, int] = {
            _GROUP_ALL: len(all_rows),
            DIMENSION_UNGROUPED: 0,
            **{name: 0 for name in self._dimension_groups},
        }
        for row in all_rows:
            g_name = str(row.get("group_name") or DIMENSION_UNGROUPED)
            counts[g_name] = counts.get(g_name, 0) + 1

        list_items: list[tuple[str, str]] = [
            (_GROUP_ALL, f"全部题目 ({counts[_GROUP_ALL]})"),
            (DIMENSION_UNGROUPED, f"{DIMENSION_UNGROUPED} ({counts[DIMENSION_UNGROUPED]})"),
            *((name, f"{name} ({counts.get(name, 0)})") for name in self._dimension_groups),
        ]

        with QSignalBlocker(self.group_list):
            self.group_list.clear()
            active_row = 0
            for idx, (key, label) in enumerate(list_items):
                item = QListWidgetItem(label)
                item.setToolTip(label)
                item.setData(Qt.ItemDataRole.UserRole, key)
                item.setSizeHint(QSize(0, 36))
                self.group_list.addItem(item)
                if key == self._active_group:
                    active_row = idx
            self.group_list.setCurrentRow(active_row)

        self._sync_group_actions()
        self._sync_sem_subpanels()
        return all_rows

    def _refresh_all(self) -> None:
        all_rows = self._refresh_group_list_only()
        self._refresh_question_cards(all_rows)

    def _sync_group_actions(self) -> None:
        is_custom = self._is_custom_group(self._active_group)
        self.rename_btn.setEnabled(is_custom)
        self.delete_btn.setEnabled(is_custom)
        if is_custom:
            self.mode_hint_label.setText(f"勾选题目即归入「{self._active_group}」")
            apply_accent_text_color(self.mode_hint_label)
        elif not self._dimension_groups:
            self.mode_hint_label.setText("先在左侧输入名称新建维度")
            apply_muted_text_color(self.mode_hint_label)
        else:
            self.mode_hint_label.setText("选择右侧下拉框或点击左侧维度直接勾选")
            apply_muted_text_color(self.mode_hint_label)
        self._sync_batch_buttons()

    def _sync_batch_buttons(self) -> None:
        is_custom = self._is_custom_group(self._active_group)
        has_visible = bool(self._visible_rows)
        self.select_visible_btn.setVisible(is_custom and has_visible)
        self.clear_visible_btn.setVisible(is_custom and has_visible)
        if not (is_custom and has_visible):
            return
        all_in_target = all(
            str(row.get("group_name") or DIMENSION_UNGROUPED) == self._active_group
            for row in self._visible_rows
        )
        any_in_target = any(
            str(row.get("group_name") or DIMENSION_UNGROUPED) == self._active_group
            for row in self._visible_rows
        )
        self.select_visible_btn.setEnabled(not all_in_target)
        self.clear_visible_btn.setEnabled(any_in_target)

    def _on_type_filter_changed(self, _index: int) -> None:
        key = str(self.type_filter_combo.currentData() or _FILTER_AUTO).strip()
        if key == self._active_type_filter:
            return
        self._active_type_filter = key
        self._refresh_all()

    def set_type_filter(self, filter_key: str) -> None:
        idx = self.type_filter_combo.findData(filter_key)
        if idx >= 0:
            self.type_filter_combo.setCurrentIndex(idx)

    def _on_select_visible_questions(self) -> None:
        if not self._is_custom_group(self._active_group) or not self._visible_rows:
            return
        indices = [to_int(row.get("entry_index"), -1) for row in self._visible_rows]
        self._apply_entries_to_dimension(indices, self._active_group)

    def _on_clear_visible_questions(self) -> None:
        if not self._is_custom_group(self._active_group) or not self._visible_rows:
            return
        indices = [
            to_int(row.get("entry_index"), -1)
            for row in self._visible_rows
            if str(row.get("group_name") or DIMENSION_UNGROUPED) == self._active_group
        ]
        if indices:
            self._apply_entries_to_dimension(indices, None)

    def _on_group_selected(self, row: int) -> None:
        item = self.group_list.item(row) if row >= 0 else None
        group_name = str(item.data(Qt.ItemDataRole.UserRole) or _GROUP_ALL) if item else _GROUP_ALL
        self._active_group = group_name
        self._sync_group_actions()
        self._refresh_question_cards()

    def _build_group_context_menu(self) -> RoundMenu:
        menu = RoundMenu(parent=self)
        rename_action = Action(FluentIcon.EDIT, "重命名维度", menu)
        rename_action.triggered.connect(self._on_rename_dimension)
        delete_action = Action(FluentIcon.DELETE, "删除维度", menu)
        delete_action.triggered.connect(self._on_delete_dimension)
        menu.addAction(rename_action)
        menu.addAction(delete_action)
        return menu

    def _on_group_context_menu(self, pos: QPoint) -> None:
        item = self.group_list.itemAt(pos)
        if item is None:
            return
        group_name = str(item.data(Qt.ItemDataRole.UserRole) or _GROUP_ALL)
        if not self._is_custom_group(group_name):
            return
        self.group_list.setCurrentItem(item)
        menu = self._build_group_context_menu()
        menu.exec(
            self.group_list.viewport().mapToGlobal(pos),
            aniType=MenuAnimationType.DROP_DOWN,
        )

    def _clear_question_cards(self) -> None:
        while self.question_layout.count():
            item = self.question_layout.takeAt(0)
            if item is None:
                continue
            if (widget := item.widget()) is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
            elif (child_layout := item.layout()) is not None:
                while child_layout.count():
                    sub = child_layout.takeAt(0)
                    if sub is not None and (sub_widget := sub.widget()) is not None:
                        sub_widget.hide()
                        sub_widget.setParent(None)
                        sub_widget.deleteLater()

    def _refresh_question_cards(self, all_rows: list[dict[str, Any]] | None = None) -> None:
        saved_scroll = self.question_scroll.verticalScrollBar().value()
        self._clear_question_cards()
        rows_source = all_rows if all_rows is not None else self._build_question_rows()
        is_custom = self._is_custom_group(self._active_group)

        if self._active_group == DIMENSION_UNGROUPED:
            rows = [
                row
                for row in rows_source
                if str(row.get("group_name") or DIMENSION_UNGROUPED) == DIMENSION_UNGROUPED
            ]
        else:
            rows = list(rows_source)

        query = self.search_edit.text().strip()
        if query:
            rows = [row for row in rows if matches_dimension_search(row, query)]

        self._visible_rows = list(rows)
        self._sync_batch_buttons()

        if not rows:
            manual_single_count = self._count_manual_single_candidates()
            if not rows_source:
                if self._active_type_filter == _FILTER_AUTO and manual_single_count > 0:
                    empty_text = (
                        f"未自动识别到量表、评价、下拉或矩阵题，"
                        f"检测到 {manual_single_count} 道单选题可切换后手动分组"
                    )
                elif self._active_type_filter != _FILTER_AUTO:
                    empty_text = "当前题型筛选下没有符合条件的题目"
                else:
                    empty_text = "当前问卷没有可分组的量表、评价、下拉或矩阵题"
            elif query:
                empty_text = "未找到匹配的题目（支持按题号/范围如 5-10、题干、选项或题型检索）"
            else:
                empty_text = "所有可分组题目均已分配维度"
            hint = CaptionLabel(empty_text, self.question_container)
            hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hint.setWordWrap(True)
            apply_muted_text_color(hint, subtle=True)
            self.question_layout.addStretch(1)
            self.question_layout.addWidget(hint)
            if not rows_source and self._active_type_filter == _FILTER_AUTO and manual_single_count > 0:
                show_all_btn = make_button(
                    f"显示全部单选题 ({manual_single_count})",
                    self.question_container,
                    icon=FluentIcon.FILTER,
                    cls=PushButton,
                    on_click=lambda: self.set_type_filter(_FILTER_ALL_SINGLE),
                )
                show_all_btn.setFixedHeight(32)
                self.question_layout.addLayout(
                    hbox(margins=(0, 6, 0, 0), items=(None, show_all_btn, None))
                )
            self.question_layout.addStretch(1)
            return

        group_choices = [DIMENSION_UNGROUPED, *self._dimension_groups]
        for row in rows:
            card = (
                self._build_checkable_question_card(row, self._active_group)
                if is_custom
                else self._build_overview_question_card(row, group_choices)
            )
            self.question_layout.addWidget(card)
        self.question_layout.addStretch(1)
        if saved_scroll > 0:
            self._restore_question_scroll(saved_scroll)
            QTimer.singleShot(0, lambda pos=saved_scroll: self._restore_question_scroll(pos))

    def _build_checkable_question_card(self, row: dict[str, Any], target_group: str) -> CardWidget:
        card = CardWidget(self.question_container)
        q_num = to_int(row.get("question_num"), 0)
        entry_index = to_int(row.get("entry_index"), -1)
        title = str(row.get("title") or f"第{q_num}题")
        type_label = str(row.get("type_label") or "")
        bias_text = str(row.get("bias_text") or "")
        option_preview = str(row.get("option_preview") or "")
        option_texts = row.get("option_texts") or []
        current_group = str(row.get("group_name") or DIMENSION_UNGROUPED)
        in_target = current_group == target_group

        check = CheckBox("", card)
        check.setChecked(in_target)
        check.toggled.connect(
            lambda checked, idx=entry_index, group=target_group: self._on_question_toggled(
                idx, group, checked
            )
        )

        num_badge = InfoBadge.info(f"Q{q_num}", parent=card)

        tooltip = (
            f"{title}\n选项：{' / '.join(str(x) for x in option_texts)}" if option_texts else title
        )
        title_label = BodyLabel(title, card)
        title_label.setToolTip(tooltip)
        title_label.setWordWrap(True)
        title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        title_label.setMinimumWidth(120)

        meta_parts = [part for part in (type_label, option_preview, bias_text) if part]
        if not in_target and current_group != DIMENSION_UNGROUPED:
            meta_parts.append(f"当前：{current_group}")
        meta_label = CaptionLabel(" · ".join(meta_parts), card)
        meta_label.setToolTip(tooltip)
        meta_label.setWordWrap(True)
        apply_muted_text_color(meta_label, subtle=True)

        entry_q_num = to_int(row.get("entry_question_num"), q_num)
        rev_btn = TogglePushButton("反向", card)
        rev_btn.setFixedSize(56, 26)
        rev_btn.setToolTip("标记为反向计分题（SEM 生成时反向映射，诊断时自动反向计分）")
        rev_btn.setChecked(entry_q_num in set(self._sem_config.reverse_question_nums))
        rev_btn.toggled.connect(lambda c, num=entry_q_num: self._on_reverse_toggled(num, c))

        check.toggled.disconnect()
        check.toggled.connect(
            lambda checked, idx=entry_index, group=target_group, ml=meta_label, t_parts=[
                p for p in (type_label, option_preview, bias_text) if p
            ]: self._on_question_toggled_in_place(idx, group, checked, ml, t_parts)
        )

        align_v = Qt.AlignmentFlag.AlignVCenter
        top_row = hbox(
            margins=0,
            spacing=10,
            items=(
                (check, 0, align_v),
                (num_badge, 0, align_v),
                (title_label, 1, align_v),
                (rev_btn, 0, align_v),
            ),
        )
        vbox(
            card,
            margins=(12, 8, 12, 8),
            spacing=4,
            items=(top_row, hbox(margins=(30, 0, 0, 0), spacing=0, items=((meta_label, 1),))),
        )
        return card

    def _build_overview_question_card(
        self, row: dict[str, Any], group_choices: Sequence[str]
    ) -> CardWidget:
        card = CardWidget(self.question_container)
        q_num = to_int(row.get("question_num"), 0)
        entry_index = to_int(row.get("entry_index"), -1)
        title = str(row.get("title") or f"第{q_num}题")
        type_label = str(row.get("type_label") or "")
        bias_text = str(row.get("bias_text") or "")
        option_preview = str(row.get("option_preview") or "")
        option_texts = row.get("option_texts") or []
        current_group = str(row.get("group_name") or DIMENSION_UNGROUPED)

        num_badge = InfoBadge.info(f"Q{q_num}", parent=card)

        tooltip = (
            f"{title}\n选项：{' / '.join(str(x) for x in option_texts)}" if option_texts else title
        )
        title_label = BodyLabel(title, card)
        title_label.setToolTip(tooltip)
        title_label.setWordWrap(True)
        title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        title_label.setMinimumWidth(120)

        meta_parts = [part for part in (type_label, option_preview, bias_text) if part]
        meta_label = CaptionLabel(" · ".join(meta_parts), card)
        meta_label.setToolTip(tooltip)
        meta_label.setWordWrap(True)
        apply_muted_text_color(meta_label, subtle=True)

        align_v = Qt.AlignmentFlag.AlignVCenter
        if self._dimension_groups:
            group_combo = ComboBox(card)
            group_combo.setFixedWidth(138)
            for name in group_choices:
                group_combo.addItem(name, userData=name)
            if (found := group_combo.findData(current_group)) >= 0:
                group_combo.setCurrentIndex(found)
            group_combo.currentIndexChanged.connect(
                lambda _idx, idx=entry_index, combo=group_combo: self._on_row_group_changed(
                    idx, combo
                )
            )
            right_widget: QWidget = group_combo
        else:
            right_label = CaptionLabel(DIMENSION_UNGROUPED, card)
            apply_muted_text_color(right_label, subtle=True)
            right_widget = right_label

        entry_q_num = to_int(row.get("entry_question_num"), q_num)
        rev_btn = TogglePushButton("反向", card)
        rev_btn.setFixedSize(56, 26)
        rev_btn.setToolTip("标记为反向计分题（SEM 生成时反向映射，诊断时自动反向计分）")
        rev_btn.setChecked(entry_q_num in set(self._sem_config.reverse_question_nums))
        rev_btn.toggled.connect(lambda c, num=entry_q_num: self._on_reverse_toggled(num, c))

        top_row = hbox(
            margins=0,
            spacing=10,
            items=(
                (num_badge, 0, align_v),
                (title_label, 1, align_v),
                (rev_btn, 0, align_v),
                (right_widget, 0, align_v),
            ),
        )
        vbox(
            card,
            margins=(12, 8, 12, 8),
            spacing=4,
            items=(top_row, hbox(margins=(4, 0, 0, 0), spacing=0, items=((meta_label, 1),))),
        )
        return card

    def _on_question_toggled_in_place(
        self,
        entry_index: int,
        target_group: str,
        checked: bool,
        meta_label: CaptionLabel,
        base_meta_parts: list[str],
    ) -> None:
        if not (0 <= entry_index < len(self._entries)):
            return
        normalized = normalize_dimension_name(target_group if checked else None)
        if normalize_dimension_name(getattr(self._entries[entry_index], "dimension", None)) == normalized:
            return
        self._entries[entry_index].dimension = normalized
        meta_label.setText(" · ".join(base_meta_parts))
        self._dimension_groups = sanitize_dimension_groups(self._dimension_groups, self._entries)
        all_rows = self._refresh_group_list_only()
        query = self.search_edit.text().strip()
        rows = [row for row in all_rows if matches_dimension_search(row, query)] if query else all_rows
        self._visible_rows = list(rows)
        self._sync_batch_buttons()
        self.changed.emit()

    def _on_question_toggled(self, entry_index: int, target_group: str, checked: bool) -> None:
        self._apply_entries_to_dimension([entry_index], target_group if checked else None)

    def _on_row_group_changed(self, entry_index: int, combo: ComboBox) -> None:
        target = str(combo.currentData() or DIMENSION_UNGROUPED).strip()
        self._apply_entries_to_dimension(
            [entry_index], None if target == DIMENSION_UNGROUPED else target
        )

    def _count_manual_single_candidates(self) -> int:
        count = 0
        for idx, entry in enumerate(self._entries):
            question_num = to_int(getattr(entry, "question_num", idx + 1), idx + 1)
            info = self._question_info_map.get(
                question_num, ensure_survey_question_meta({}, index=question_num)
            )
            if (
                str(getattr(entry, "question_type", "") or "").strip().lower() == "single"
                and question_can_manually_group(entry, info)
            ):
                count += 1
        return count

    def _matches_type_filter(
        self,
        entry: QuestionEntry,
        info: SurveyQuestionMeta,
        *,
        auto_supported: bool,
        has_assigned_dim: bool,
    ) -> bool:
        q_type = str(getattr(entry, "question_type", "") or "").strip().lower()
        filt = self._active_type_filter
        if filt == _FILTER_ALL_SINGLE:
            return question_can_manually_group(entry, info)
        if filt == _FILTER_SCALE_SCORE:
            return q_type in {"scale", "score"}
        if filt == _FILTER_MATRIX:
            return q_type == "matrix"
        if filt == _FILTER_ORDINAL_SINGLE:
            return q_type == "single" and auto_supported
        if filt == _FILTER_DROPDOWN:
            return q_type == "dropdown"
        return auto_supported or (has_assigned_dim and question_can_manually_group(entry, info))

    def _build_question_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, entry in enumerate(self._entries):
            question_num = to_int(getattr(entry, "question_num", idx + 1), idx + 1)
            info = self._question_info_map.get(
                question_num, ensure_survey_question_meta({}, index=question_num)
            )
            auto_supported = question_supports_dimension_grouping(entry, info)
            has_assigned_dim = normalize_dimension_name(getattr(entry, "dimension", None)) is not None
            if not self._matches_type_filter(
                entry, info, auto_supported=auto_supported, has_assigned_dim=has_assigned_dim
            ):
                continue
            option_texts = extract_option_texts(entry, info)
            rows.append(
                {
                    "entry_index": idx,
                    "entry_question_num": question_num,
                    "group_name": entry_dimension_label(entry),
                    "question_num": info.display_num or question_num,
                    "title": self._resolve_entry_title(entry, info, idx),
                    "type_label": self._resolve_entry_type_label(
                        entry, info, auto_supported=auto_supported
                    ),
                    "bias_text": summarize_bias(entry),
                    "option_texts": option_texts,
                    "option_preview": summarize_option_preview(option_texts),
                }
            )
        return sorted(rows, key=lambda item: int(item["question_num"]))

    @staticmethod
    def _resolve_entry_title(entry: QuestionEntry, info: SurveyQuestionMeta, index: int) -> str:
        return (
            str(getattr(entry, "question_title", "") or "").strip()
            or str(info.get("title") or "").strip()
            or f"第{index + 1}题"
        )

    @staticmethod
    def _resolve_entry_type_label(
        entry: QuestionEntry, info: SurveyQuestionMeta, *, auto_supported: bool = True
    ) -> str:
        option_texts = extract_option_texts(entry, info)
        info_opts = to_int(info.get("options"), 0) if isinstance(info, dict) else to_int(getattr(info, "options", 0), 0)
        opt_cnt = max(len(option_texts), info_opts, to_int(getattr(entry, "option_count", 0), 0))
        pts_tag = f" ({opt_cnt}点)" if opt_cnt >= 3 else ""
        if normalize_question_type_code(info.get("type_code")) == "5" and info.get("is_rating"):
            return f"评价题{pts_tag}"
        q_type = str(getattr(entry, "question_type", "") or "").strip().lower()
        if q_type == "single":
            return f"量表型单选{pts_tag}" if auto_supported else "单选题"
        base = {
            "scale": "量表题",
            "score": "评价题",
            "dropdown": "下拉题",
            "matrix": "矩阵题",
        }.get(q_type, "量表题")
        return f"{base}{pts_tag}" if q_type in {"scale", "score", "matrix"} else base

    def _validate_new_dimension_name(
        self, raw_value: Any, *, old_name: str | None = None
    ) -> str | None:
        normalized = normalize_dimension_name(raw_value)
        if not normalized or normalized == _GROUP_ALL:
            self._toast("维度名称不能为空，也不能叫“未分组”", "warning")
            return None
        if old_name and normalized == old_name:
            return normalized
        if normalized in set(self._dimension_groups):
            self._toast(f"维度「{normalized}」已存在", "warning")
            return None
        return normalized

    def _on_add_dimension(self) -> None:
        raw_name = self.name_edit.text().strip()
        if not raw_name:
            self._toast("请先输入维度名称", "warning")
            return
        normalized = self._validate_new_dimension_name(raw_name)
        if not normalized:
            return
        self.name_edit.clear()
        self._dimension_groups.append(normalized)
        self._active_group = normalized
        self._commit_dimension_change()

    def _on_rename_dimension(self) -> None:
        current_name = self._active_group
        if not self._is_custom_group(current_name):
            return
        dialog = DimensionNameDialog("重命名维度", "保存", current_name, self.window() or self)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        new_name = self._validate_new_dimension_name(dialog.get_value(), old_name=current_name)
        if not new_name or new_name == current_name:
            return
        self._dimension_groups = [
            new_name if name == current_name else name for name in self._dimension_groups
        ]
        for entry in self._entries:
            if normalize_dimension_name(getattr(entry, "dimension", None)) == current_name:
                entry.dimension = new_name
        if current_name in self._sem_config.dimension_settings:
            self._sem_config.dimension_settings[new_name] = (
                self._sem_config.dimension_settings.pop(current_name)
            )
        for path in self._sem_config.paths:
            if path.source == current_name:
                path.source = new_name
            if path.target == current_name:
                path.target = new_name
        for mod in self._sem_config.moderations:
            if mod.predictor == current_name:
                mod.predictor = new_name
            if mod.moderator == current_name:
                mod.moderator = new_name
            if mod.outcome == current_name:
                mod.outcome = new_name
        self._active_group = new_name
        self._commit_dimension_change()

    def _on_delete_dimension(self) -> None:
        current_name = self._active_group
        if not self._is_custom_group(current_name):
            return
        assigned_count = sum(
            1
            for entry in self._entries
            if normalize_dimension_name(getattr(entry, "dimension", None)) == current_name
        )
        box = MessageBox(
            "确认删除维度",
            f"删除后，当前维度下的 {assigned_count} 道题会回到“未分组”。",
            self.window() or self,
        )
        box.yesButton.setText("确认删除")
        box.cancelButton.setText("取消")
        if not box.exec():
            return
        self._dimension_groups = [name for name in self._dimension_groups if name != current_name]
        for entry in self._entries:
            if normalize_dimension_name(getattr(entry, "dimension", None)) == current_name:
                entry.dimension = None
        self._sem_config.dimension_settings.pop(current_name, None)
        self._sem_config.paths = [
            p
            for p in self._sem_config.paths
            if p.source != current_name and p.target != current_name
        ]
        self._sem_config.moderations = [
            m
            for m in self._sem_config.moderations
            if current_name not in {m.predictor, m.moderator, m.outcome}
        ]
        self._active_group = _GROUP_ALL
        self._commit_dimension_change()

    def _apply_entries_to_dimension(
        self, entry_indices: Sequence[int], dimension_name: str | None
    ) -> bool:
        normalized = normalize_dimension_name(dimension_name)
        changed = False
        for idx in sorted(set(entry_indices)):
            if not isinstance(idx, int) or not (0 <= idx < len(self._entries)):
                continue
            if (
                normalize_dimension_name(getattr(self._entries[idx], "dimension", None))
                == normalized
            ):
                continue
            self._entries[idx].dimension = normalized
            changed = True
        if changed:
            self._commit_dimension_change()
        return changed
