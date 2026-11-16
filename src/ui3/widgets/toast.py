"""Transient toast notifications — bottom-right, auto-dismissing.

A single ``ToastHost`` overlays the main window; ``show(text, level)`` stacks a
labelled pill that fades out after a TTL. Levels map to palette roles
(info/ok/warn/error). Qt-native (QLabel + QTimer + QPropertyAnimation), so no
DPG-style manual tick loop.
"""
from __future__ import annotations

import html
from typing import List

from PySide6.QtCore import QPropertyAnimation, Qt, QTimer
from PySide6.QtWidgets import (
    QGraphicsOpacityEffect, QLabel, QMainWindow, QVBoxLayout, QWidget,
)

from ui3.design import Palette, Radius, Space

_LEVEL_ROLE = {
    "info": "accent",
    "ok": "ok",
    "warn": "warn",
    "error": "danger",
}


class ToastHost(QWidget):
    """Overlay pinned to the bottom-right of its parent."""

    def __init__(self, parent: QWidget, palette: Palette) -> None:
        super().__init__(parent)
        self._palette = palette
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(Space.sm)
        lay.setAlignment(Qt.AlignBottom | Qt.AlignRight)
        self._lay = lay
        self._toasts: List[QLabel] = []
        self._reposition()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette

    def show_toast(self, text: str, level: str = "info",
                   ttl_ms: int = 4000) -> None:
        role = _LEVEL_ROLE.get(level, "accent")
        color = getattr(self._palette, role, self._palette.accent)
        # A neutral raised pill; the level is a coloured leading dot (the
        # same vocabulary as the status bar), not a tinted border.
        pill = QLabel(self)
        pill.setTextFormat(Qt.RichText)
        pill.setText(f'<span style="color:{color}">●</span>&nbsp;&nbsp;'
                     f"{html.escape(str(text))}")
        pill.setAccessibleName(str(text))
        pill.setStyleSheet(
            f"background: {self._palette.surface_high};"
            f" color: {self._palette.text};"
            f" border: 1px solid {self._palette.border};"
            f" border-radius: {Radius.card}px;"
            f" padding: {Space.sm}px {Space.md}px;")
        pill.setWordWrap(True)
        pill.setMaximumWidth(360)
        self._lay.addWidget(pill)
        self._toasts.append(pill)
        self._reposition()
        self.raise_()   # above docks/status bar built after the host
        # Context object = the pill: Qt cancels the timer if the pill (or the
        # window owning it) is destroyed first, so a late tick can never touch
        # a deleted widget.
        QTimer.singleShot(ttl_ms, pill, lambda: self._dismiss(pill))

    def _dismiss(self, pill: QLabel) -> None:
        if pill not in self._toasts:
            return
        # windowOpacity is a no-op on a child widget — fade through an
        # opacity effect instead. Exit is short and quiet (200 ms).
        effect = QGraphicsOpacityEffect(pill)
        pill.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", self)
        anim.setDuration(200)
        anim.setStartValue(1.0)
        anim.setEndValue(0.0)
        anim.finished.connect(lambda: self._remove(pill))
        anim.start()
        pill._fade_anim = anim  # keep a ref alive

    def _remove(self, pill: QLabel) -> None:
        if pill in self._toasts:
            self._toasts.remove(pill)
            self._lay.removeWidget(pill)
            pill.deleteLater()
        self._reposition()

    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        margin = Space.lg
        w, h = 400, 300
        bottom = 0
        if isinstance(parent, QMainWindow) and parent.statusBar().isVisible():
            bottom = parent.statusBar().height()   # never under the status bar
        self.setGeometry(parent.width() - w - margin,
                         parent.height() - h - margin - bottom, w, h)

    def resize_to_parent(self) -> None:
        self._reposition()
