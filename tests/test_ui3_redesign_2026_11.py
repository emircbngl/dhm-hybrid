"""ui3 macOS-style redesign (2026-11) — frame-only changes, pinned.

Covers the decisions Emir approved: system-following theme, Apple-blue accent
with AA contrast, a toolbar with the workflow-mode segmented control, one
title per dock, a levelled status dot + busy bar, sentence-case captions —
and, above all, that a theme switch never touches the scientific canvas
(image data, contrast levels, colormap LUT, scalebar).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def qapp():
    from ui3.app import apply_theme, build_app
    app = build_app([])
    apply_theme(app, "dark")
    return app


@pytest.fixture(scope="module")
def win(qapp):
    """One window for the module, destroyed deterministically at the end —
    left to the GC, a MainWindow (worker bridge, panel threads, timers) can be
    torn down in the middle of a later test's event loop."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from ui3.main_window import MainWindow
    from ui3.state import Ui3State
    st = Ui3State(theme="dark", onboarding_seen=True)
    w = MainWindow(st)
    yield w
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qapp.processEvents()
    # Collect this module's cyclic garbage (lambdas closing over widgets) here,
    # on the GUI thread — otherwise the cyclic GC can finalize those Qt
    # wrappers at an arbitrary later point, e.g. while another test pumps
    # events with a worker thread live (the known WorkerBridge-teardown
    # segfault in test_ui3_viewer_dialogs).
    import gc
    gc.collect()


# --- tokens ---------------------------------------------------------------

def test_system_theme_resolves_to_a_concrete_palette(qapp):
    from ui3.design import PALETTES, THEME_NAMES, get_palette, resolve_theme_name
    assert THEME_NAMES[0] == "system"
    assert resolve_theme_name("system") in ("dark", "light")
    assert get_palette("system") in PALETTES.values()
    assert resolve_theme_name("nonsense") == "dark"
    assert resolve_theme_name("LIGHT") == "light"


def test_primary_label_and_field_text_meet_aa_normal():
    """White labels on the accent and body text in fields/buttons are normal-
    size text, so they need 4.5:1, not the 3:1 'large/UI' threshold."""
    from ui3 import wcag
    from ui3.design import PALETTES
    for p in PALETTES.values():
        audit = wcag.audit_palette(p)
        for pair in ("on_accent/accent", "text/field", "text/control"):
            assert audit[pair]["threshold"] == wcag.AA_NORMAL
            assert audit[pair]["passes"], (p.name, pair, audit[pair])


def test_apple_blue_accent_in_light_and_dark():
    from ui3.design import DARK, LIGHT
    assert LIGHT.accent == "#0066cc"      # Apple link blue, 5.6:1 on white
    assert DARK.accent == "#0a72e6"       # system blue, darkened for AA


def test_qss_uses_system_font_not_a_css_alias():
    """'-apple-system' is not a Qt family: Qt fell back to a substitute face
    and logged an alias-population warning on every launch."""
    from ui3.design import PALETTES, build_qss
    for p in PALETTES.values():
        qss = build_qss(p)
        assert "-apple-system" not in qss
        assert 'QPushButton[segment="first"]' in qss
        assert 'QLabel[role="section"]' in qss


def test_app_font_has_tabular_figures(qapp):
    from PySide6.QtGui import QFont
    f = qapp.font()
    try:
        assert f.featureValue(QFont.Tag("tnum")) == 1
    except AttributeError:  # Qt < 6.7 has no OpenType feature API
        pytest.skip("QFont features unavailable")


# --- shell ----------------------------------------------------------------

def test_toolbar_mode_segments_drive_and_follow_workflow(win):
    from ui3.main_window import WORKFLOW_MODES
    assert list(win._mode_buttons) == WORKFLOW_MODES
    win._mode_buttons["Acquire"].click()
    assert win._state.workflow_mode == "Acquire"
    assert [m for m, b in win._mode_buttons.items() if b.isChecked()] == ["Acquire"]
    win._apply_workflow_mode("Report")          # e.g. from the View menu
    assert [m for m, b in win._mode_buttons.items() if b.isChecked()] == ["Report"]


def test_toolbar_load_and_reconstruct_are_present(win):
    from PySide6.QtWidgets import QPushButton
    assert win.btn_tb_load.text().startswith("Load hologram")
    assert win.btn_tb_reconstruct.property("role") == "primary"
    # Load lives once now — not duplicated at the top of the control dock.
    dock_wrap = win._docks["reconstruct"].widget().widget()
    assert not [b for b in dock_wrap.findChildren(QPushButton)
                if b.text().startswith("Load hologram")]


def test_tabbed_docks_drop_duplicate_title_lone_dock_keeps_it(win):
    win._apply_workflow_mode("Analyse")         # 4 tabbed feature docks
    for key in ("focus", "qpi", "depth", "ai"):
        if key in win._docks:
            assert win._docks[key].titleBarWidget() is not None, key
    win._apply_workflow_mode("Report")          # the export dock is alone
    assert win._docks["report"].titleBarWidget() is None


def test_status_dot_tracks_level_and_busy_bar_tracks_jobs(win):
    win.set_status("done", "ok")
    assert win._status_dot.property("role") == "ok"
    win.set_status("careful", "warn")
    assert win._status_dot.property("role") == "warn"
    win.set_status("broke", "error")
    assert win._status_dot.property("role") == "danger"
    win.set_status("plain")
    assert win._status_dot.property("role") == "dot"
    win._on_busy(True, "Reconstructing…")
    assert win._busy_bar.isVisibleTo(win)
    win._on_busy(False, "")
    assert not win._busy_bar.isVisibleTo(win)


def test_theme_menu_and_palette_offer_system(win):
    ids = {c.id for c in win.commands.all()}
    assert "theme_system" in ids
    win._apply_theme("system")
    assert win._state.theme == "system"
    assert win._theme_actions["system"].isChecked()
    assert not win._theme_actions["dark"].isChecked()


# --- the scientific canvas is untouched by the frame ----------------------

def test_theme_switch_leaves_image_levels_lut_and_scalebar_identical(win):
    rng = np.random.default_rng(7)
    phase = rng.uniform(-np.pi, np.pi, (96, 128)).astype(np.float32)
    panel = win.panel_phase
    panel.set_image(phase, pixel_size_um=0.5)

    def snapshot():
        img = panel._img
        return (np.array(img.image, copy=True), tuple(img.getLevels()),
                np.array(img.lut, copy=True), panel._cmap_name,
                panel._sb_text.toPlainText() if panel._sb_text else None)

    before = snapshot()
    assert before[4]                     # a scalebar label exists
    for theme in ("light", "high_contrast", "midnight", "system", "dark"):
        win._apply_theme(theme)
        after = snapshot()
        assert np.array_equal(before[0], after[0]), theme
        assert before[1] == after[1], theme
        assert np.array_equal(before[2], after[2]), theme
        assert before[3] == after[3], theme
        assert before[4] == after[4], theme


# --- panels ---------------------------------------------------------------

def test_device_captions_sentence_case_and_arrow_jog_labels(win):
    from PySide6.QtWidgets import QLabel
    panel = win._panels.get("device")
    if panel is None:
        pytest.skip("device panel unavailable")
    captions = [lbl.text() for lbl in panel.findChildren(QLabel)
                if lbl.property("role") == "section"]
    assert captions == ["Stage", "Shutter", "Illumination"]
    labels = [b.text() for b in panel._stage_buttons]
    assert not any("\\" in t or "/" in t for t in labels)
    assert panel.btn_yplus.text() == "↑  Y+" and panel.btn_home.text() == "Home"


def test_toast_escapes_text_and_shows_level_dot(win):
    from PySide6.QtWidgets import QLabel
    win.toast("<b>raw</b> & more", "error")
    pills = win._toasts.findChildren(QLabel)
    assert pills
    txt = pills[-1].text()
    assert "&lt;b&gt;raw&lt;/b&gt; &amp; more" in txt
    assert win._palette.danger in txt and "●" in txt
    for pill in list(win._toasts._toasts):
        win._toasts._remove(pill)
