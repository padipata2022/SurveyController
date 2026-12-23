from __future__ import annotations

import math
from collections.abc import Sequence

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QWidget
from qfluentwidgets import isDarkTheme

from software.core.psychometrics.sem_spec import (
    ModerationSpec,
    StructuralPathSpec,
    topological_sort_dimensions,
)


def _point_to_segment_distance(pt: QPointF, a: QPointF, b: QPointF) -> float:
    dx, dy = b.x() - a.x(), b.y() - a.y()
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-6:
        return math.hypot(pt.x() - a.x(), pt.y() - a.y())
    t = max(0.0, min(1.0, ((pt.x() - a.x()) * dx + (pt.y() - a.y()) * dy) / seg_len_sq))
    proj_x, proj_y = a.x() + t * dx, a.y() + t * dy
    return math.hypot(pt.x() - proj_x, pt.y() - proj_y)


class SemPathCanvas(QWidget):
    """Interactive layered SEM path graph: click two nodes to add a path, click an edge to select it."""

    nodeClicked = Signal(str)
    edgeClicked = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dimensions: list[str] = []
        self._paths: list[StructuralPathSpec] = []
        self._moderations: list[ModerationSpec] = []
        self._selected_source: str | None = None
        self._selected_edge: tuple[str, str] | None = None
        self._node_rects: dict[str, QRectF] = {}
        self._edge_segments: list[tuple[tuple[str, str], QPointF, QPointF]] = []
        self.setMinimumHeight(184)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_graph(
        self,
        dimensions: Sequence[str],
        paths: Sequence[StructuralPathSpec],
        moderations: Sequence[ModerationSpec],
        *,
        selected_source: str | None = None,
        selected_edge: tuple[str, str] | None = None,
    ) -> None:
        self._dimensions = list(dict.fromkeys(str(d).strip() for d in dimensions if str(d).strip()))
        self._paths = [p for p in paths if p.enabled]
        self._moderations = [m for m in moderations if m.enabled]
        self._selected_source = selected_source if selected_source in self._dimensions else None
        self._selected_edge = selected_edge
        self._update_recommended_height()
        self.update()

    def _compute_layers(self) -> list[list[str]]:
        if not self._dimensions:
            return []
        ordered, _has_cycle, _ = topological_sort_dimensions(
            self._dimensions, self._paths, self._moderations
        )
        valid = set(ordered)
        parents: dict[str, list[str]] = {d: [] for d in ordered}
        for p in self._paths:
            if p.source in valid and p.target in valid:
                parents[p.target].append(p.source)
        for mod in self._moderations:
            if mod.predictor in valid and mod.outcome in valid:
                parents[mod.outcome].append(mod.predictor)
            if mod.moderator in valid and mod.outcome in valid:
                parents[mod.outcome].append(mod.moderator)

        depth: dict[str, int] = {}
        for d in ordered:
            ps = [p for p in parents[d] if p in depth]
            depth[d] = (max(depth[p] for p in ps) + 1) if ps else 0

        # Spread completely unconnected dimensions across 2 columns if many exist
        max_depth = max(depth.values(), default=0)
        if max_depth == 0 and len(ordered) >= 4:
            half = (len(ordered) + 1) // 2
            return [ordered[:half], ordered[half:]]

        layers: list[list[str]] = [[] for _ in range(max_depth + 1)]
        for d in ordered:
            layers[depth[d]].append(d)
        return [layer for layer in layers if layer]

    def _update_recommended_height(self) -> None:
        layers = self._compute_layers()
        max_rows = max((len(layer) for layer in layers), default=1)
        desired = max(180, min(320, 44 + max_rows * 56))
        if self.minimumHeight() != desired:
            self.setMinimumHeight(desired)
            self.updateGeometry()

    def _compute_node_rects(self) -> tuple[dict[str, QRectF], dict[str, int]]:
        layers = self._compute_layers()
        if not layers:
            return {}, {}
        w = max(320.0, float(self.width()))
        h = max(180.0, float(self.height()))
        pad_x, pad_y = 22.0, 32.0
        n_cols = len(layers)
        node_h = 38.0
        usable_w = max(120.0, w - 2.0 * pad_x)
        node_w = min(148.0, max(92.0, (usable_w - max(0, n_cols - 1) * 68.0) / max(1, n_cols)))
        col_step = (usable_w - node_w) / float(max(1, n_cols - 1)) if n_cols > 1 else 0.0

        rects: dict[str, QRectF] = {}
        col_of: dict[str, int] = {}
        for col_idx, layer in enumerate(layers):
            cx = (
                w / 2.0
                if n_cols == 1
                else pad_x + node_w / 2.0 + col_idx * col_step
            )
            n_rows = len(layer)
            usable_h = max(node_h, h - 2.0 * pad_y)
            row_step = usable_h / float(n_rows)
            for row_idx, dim in enumerate(layer):
                cy = pad_y + row_step * (row_idx + 0.5)
                rects[dim] = QRectF(cx - node_w / 2.0, cy - node_h / 2.0, node_w, node_h)
                col_of[dim] = col_idx
        return rects, col_of

    @staticmethod
    def _anchor_points(src_rect: QRectF, dst_rect: QRectF) -> tuple[QPointF, QPointF]:
        sc, dc = src_rect.center(), dst_rect.center()
        dx, dy = dc.x() - sc.x(), dc.y() - sc.y()
        if abs(dx) >= abs(dy) * 0.65:
            if dx >= 0:
                return QPointF(src_rect.right(), sc.y()), QPointF(dst_rect.left(), dc.y())
            return QPointF(src_rect.left(), sc.y()), QPointF(dst_rect.right(), dc.y())
        if dy >= 0:
            return QPointF(sc.x(), src_rect.bottom()), QPointF(dc.x(), dst_rect.top())
        return QPointF(sc.x(), src_rect.top()), QPointF(dc.x(), dst_rect.bottom())

    @staticmethod
    def _draw_arrowhead(painter: QPainter, start: QPointF, tip: QPointF, color: QColor) -> None:
        angle = math.atan2(tip.y() - start.y(), tip.x() - start.x())
        size = 8.5
        spread = math.radians(26.0)
        p1 = QPointF(
            tip.x() - size * math.cos(angle - spread),
            tip.y() - size * math.sin(angle - spread),
        )
        p2 = QPointF(
            tip.x() - size * math.cos(angle + spread),
            tip.y() - size * math.sin(angle + spread),
        )
        painter.save()
        painter.setBrush(color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(QPolygonF([tip, p1, p2]))
        painter.restore()

    def paintEvent(self, event: object) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        dark = isDarkTheme()

        bg_color = QColor("#242424") if dark else QColor("#f7f9fc")
        border_color = QColor("#3a3a3a") if dark else QColor("#dfe6f0")
        node_bg = QColor("#2f2f2f") if dark else QColor("#ffffff")
        node_border = QColor("#555555") if dark else QColor("#c5d2e3")
        text_color = QColor("#f0f0f0") if dark else QColor("#222831")
        muted_color = QColor("#a0a0a0") if dark else QColor("#6c7a89")
        accent = QColor("#0078d4")
        pos_edge_color = QColor("#2b88d8") if dark else QColor("#0067c0")
        neg_edge_color = QColor("#e8685c") if dark else QColor("#c43e1c")
        mod_edge_color = QColor("#d49b35") if dark else QColor("#b36b00")
        pill_bg = QColor("#1f1f1f") if dark else QColor("#ffffff")

        # Background frame
        bg_rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        painter.setBrush(bg_color)
        painter.setPen(QPen(border_color, 1.0))
        painter.drawRoundedRect(bg_rect, 8.0, 8.0)

        self._node_rects, col_of = self._compute_node_rects()
        self._edge_segments = []

        if not self._node_rects:
            painter.setPen(muted_color)
            painter.drawText(
                bg_rect,
                Qt.AlignmentFlag.AlignCenter,
                "先在「1. 题目分组」新建维度并分组后，可在此直接点击两个维度节点建立路径",
            )
            return

        # 1. Draw structural path edges (arc skipped-layer edges above intermediate nodes)
        edge_midpoints: dict[tuple[str, str], QPointF] = {}
        placed_badges: list[QRectF] = []
        label_font = QFont(self.font())
        label_font.setPointSize(max(8, label_font.pointSize() - 1))
        painter.setFont(label_font)
        label_fm = QFontMetrics(label_font)

        def _place_badge(center: QPointF, text: str) -> QRectF:
            tw = label_fm.horizontalAdvance(text) + 10
            th = label_fm.height() + 4
            for dy in (0.0, 18.0, -18.0, 32.0, -32.0):
                rect = QRectF(center.x() - tw / 2.0, center.y() + dy - th / 2.0, tw, th)
                if not any(rect.intersects(existing) for existing in placed_badges):
                    placed_badges.append(rect)
                    return rect
            fallback = QRectF(center.x() - tw / 2.0, center.y() - th / 2.0, tw, th)
            placed_badges.append(fallback)
            return fallback

        for path in self._paths:
            if path.source not in self._node_rects or path.target not in self._node_rects:
                continue
            src_rect = self._node_rects[path.source]
            dst_rect = self._node_rects[path.target]
            col_span = abs(col_of.get(path.target, 0) - col_of.get(path.source, 0))
            key = (path.source, path.target)
            is_selected = self._selected_edge == key
            color = accent if is_selected else (pos_edge_color if path.beta >= 0 else neg_edge_color)
            pen = QPen(color, 2.6 if is_selected else 1.8)
            painter.setPen(pen)

            if col_span >= 2:
                p_start = QPointF(src_rect.center().x(), src_rect.top())
                p_end = QPointF(dst_rect.center().x(), dst_rect.top())
                lift = max(14.0, min(p_start.y(), p_end.y()) - 38.0)
                ctrl = QPointF((p_start.x() + p_end.x()) / 2.0, lift)
                curve = QPainterPath(p_start)
                curve.quadTo(ctrl, p_end)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(curve)
                self._draw_arrowhead(painter, ctrl, p_end, color)
                mid = QPointF(
                    0.25 * p_start.x() + 0.5 * ctrl.x() + 0.25 * p_end.x(),
                    0.25 * p_start.y() + 0.5 * ctrl.y() + 0.25 * p_end.y(),
                )
                self._edge_segments.append((key, p_start, mid))
                self._edge_segments.append((key, mid, p_end))
            else:
                p_start, p_end = self._anchor_points(src_rect, dst_rect)
                self._edge_segments.append((key, p_start, p_end))
                mid = QPointF((p_start.x() + p_end.x()) / 2.0, (p_start.y() + p_end.y()) / 2.0)
                painter.drawLine(p_start, p_end)
                self._draw_arrowhead(painter, p_start, p_end, color)

            edge_midpoints[key] = mid

            badge_text = f"β={path.beta:+.2f}"
            badge_rect = _place_badge(mid, badge_text)
            painter.setBrush(pill_bg)
            painter.setPen(QPen(color, 1.0))
            painter.drawRoundedRect(badge_rect, 4.0, 4.0)
            painter.setPen(color)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)

        # 2. Draw moderation dashed arrows pointing to target edge midpoint (or outcome node)
        for mod in self._moderations:
            if mod.moderator not in self._node_rects or mod.outcome not in self._node_rects:
                continue
            w_rect = self._node_rects[mod.moderator]
            target_pt = edge_midpoints.get((mod.predictor, mod.outcome))
            if target_pt is None:
                start_pt, target_pt = self._anchor_points(w_rect, self._node_rects[mod.outcome])
            else:
                wc = w_rect.center()
                start_pt = (
                    QPointF(wc.x(), w_rect.bottom())
                    if target_pt.y() >= wc.y()
                    else QPointF(wc.x(), w_rect.top())
                )
            dash_pen = QPen(mod_edge_color, 1.6, Qt.PenStyle.DashLine)
            painter.setPen(dash_pen)
            curve = QPainterPath(start_pt)
            ctrl = QPointF((start_pt.x() + target_pt.x()) / 2.0, start_pt.y())
            curve.quadTo(ctrl, target_pt)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(curve)
            self._draw_arrowhead(painter, ctrl, target_pt, mod_edge_color)

            m_mid = QPointF(
                0.25 * start_pt.x() + 0.5 * ctrl.x() + 0.25 * target_pt.x(),
                0.25 * start_pt.y() + 0.5 * ctrl.y() + 0.25 * target_pt.y(),
            )
            mod_text = f"\u03b3={mod.beta:+.2f}"
            m_rect = _place_badge(m_mid, mod_text)
            painter.setBrush(pill_bg)
            painter.setPen(QPen(mod_edge_color, 1.0))
            painter.drawRoundedRect(m_rect, 4.0, 4.0)
            painter.setPen(mod_edge_color)
            painter.drawText(m_rect, Qt.AlignmentFlag.AlignCenter, mod_text)

        # 3. Draw dimension nodes
        node_font = QFont(self.font())
        node_font.setBold(True)
        painter.setFont(node_font)
        node_fm = QFontMetrics(node_font)

        for dim, rect in self._node_rects.items():
            is_src = dim == self._selected_source
            painter.setBrush(QColor("#e8f3ff") if (is_src and not dark) else (QColor("#1e3a5f") if is_src else node_bg))
            painter.setPen(QPen(accent if is_src else node_border, 2.2 if is_src else 1.2))
            painter.drawRoundedRect(rect, 8.0, 8.0)

            elided = node_fm.elidedText(
                dim, Qt.TextElideMode.ElideRight, int(rect.width() - 16)
            )
            painter.setPen(accent if is_src else text_color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, elided)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        pt = event.position()
        for dim, rect in self._node_rects.items():
            if rect.contains(pt):
                self.nodeClicked.emit(dim)
                return
        best_edge: tuple[str, str] | None = None
        best_dist = 14.0
        for edge_key, a, b in self._edge_segments:
            dist = _point_to_segment_distance(pt, a, b)
            if dist < best_dist:
                best_dist = dist
                best_edge = edge_key
        if best_edge is not None:
            self.edgeClicked.emit(best_edge[0], best_edge[1])
            return
        super().mousePressEvent(event)


__all__ = ["SemPathCanvas"]
