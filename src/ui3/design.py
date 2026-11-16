"""ui3 design system — pure-data tokens + a Qt stylesheet builder.

Qt-free on purpose: the palettes and scales are plain dataclasses/dicts so
they can be unit-tested and WCAG-audited (``ui3.wcag``) without a running
QApplication. ``build_qss(palette)`` is the only Qt-adjacent function and it
only emits a string.

Aesthetic — a macOS-native instrument (2026-11 redesign). The frame follows
Apple's desktop conventions so it disappears behind the data:

* the system font (SF on macOS) with tabular figures, not a CSS alias list;
* grouped "inset" cards (10 px radius) with a quiet section caption above;
* filled controls with a single accent (system blue) for selection, focus and
  the one primary action per area — never decoration;
* segmented controls for mutually exclusive choices (tabs, workflow mode);
* status colours (green / orange / red) reserved for live state.

The scientific canvas is not part of the frame: colormaps, scalebars and
readout values are owned by ``viewport.py`` / ``core`` and are untouched here.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict


@dataclass(frozen=True)
class Palette:
    """A full colour set. All values are ``#rrggbb`` strings."""
    name: str
    bg: str            # window background (sidebar / chrome)
    surface: str       # grouped cards, image tiles
    surface_high: str  # raised strips: headers, segmented-control track
    border: str        # card outline / hairline
    text: str          # primary text
    text_muted: str    # secondary text, captions, disabled
    accent: str        # system accent — selection, focus, primary action
    armed: str         # a control is armed / pending (orange)
    ok: str            # success / connected (green)
    warn: str          # caution (orange)
    danger: str        # error / destructive (red)
    # Image display background (the letterbox around the data, not the data).
    view_bg: str
    # --- controls (2026-11 redesign) --------------------------------------
    on_accent: str = "#ffffff"      # text / glyphs drawn on an accent fill
    accent_hover: str = "#000000"   # accent fill under the pointer
    field: str = "#000000"          # text-field / spin-box fill
    control: str = "#000000"        # push-button fill
    control_border: str = "#000000" # push-button / field outline
    control_hover: str = "#000000"  # push-button fill under the pointer
    control_pressed: str = "#000000"
    selected: str = "#000000"       # segmented-control thumb
    separator: str = "#000000"      # hairlines inside cards, status bar rule
    knob: str = "#ffffff"           # slider knob

    def as_dict(self) -> Dict[str, str]:
        return asdict(self)


# --- The shipped palettes -------------------------------------------------
# Values follow Apple's macOS system colours, adjusted where the stock value
# misses WCAG-AA on our surfaces (e.g. light-mode blue #007AFF is 4.0:1 on
# white; #0066CC is 5.6:1). Every pair in ``ui3.wcag`` is verified in
# tests/test_ui3_spine.py.

DARK = Palette(
    name="dark",
    bg="#161618",
    surface="#1e1e20",
    surface_high="#2a2a2d",
    border="#323235",
    text="#f5f5f7",
    text_muted="#a1a1a6",
    accent="#0a72e6",
    armed="#ff9f0a",
    ok="#30d158",
    warn="#ff9f0a",
    danger="#ff453a",
    view_bg="#0c0c0d",
    on_accent="#ffffff",
    accent_hover="#2a85f0",
    field="#2a2a2d",
    control="#3a3a3d",
    control_border="#3a3a3d",
    control_hover="#46464a",
    control_pressed="#545458",
    selected="#5a5a5f",
    separator="#2e2e31",
    knob="#e5e5ea",
)

LIGHT = Palette(
    name="light",
    bg="#f5f5f7",
    surface="#ffffff",
    surface_high="#e9e9ee",
    border="#e1e1e6",
    text="#1d1d1f",
    text_muted="#6e6e73",
    accent="#0066cc",
    armed="#b25000",
    ok="#1f7a35",
    warn="#b25000",
    danger="#d70015",
    view_bg="#ececf0",
    on_accent="#ffffff",
    accent_hover="#0071e3",
    field="#ffffff",
    control="#ffffff",
    control_border="#c9c9ce",
    control_hover="#f5f5f7",
    control_pressed="#e5e5ea",
    selected="#ffffff",
    separator="#ececf0",
    knob="#ffffff",
)

MIDNIGHT = Palette(
    name="midnight",
    bg="#0b0d12",
    surface="#12151c",
    surface_high="#1b1f29",
    border="#262b37",
    text="#eef1f6",
    text_muted="#9aa3b2",
    accent="#0a72e6",
    armed="#ff9f0a",
    ok="#30d158",
    warn="#ff9f0a",
    danger="#ff453a",
    view_bg="#05060a",
    on_accent="#ffffff",
    accent_hover="#2a85f0",
    field="#1b1f29",
    control="#262b37",
    control_border="#262b37",
    control_hover="#303644",
    control_pressed="#3b4252",
    selected="#3b4252",
    separator="#1f2430",
    knob="#e5e5ea",
)

HIGH_CONTRAST = Palette(
    name="high_contrast",
    bg="#000000",
    surface="#000000",
    surface_high="#111111",
    border="#ffffff",
    text="#ffffff",
    text_muted="#e0e0e0",
    accent="#ffd000",
    armed="#ffd000",
    ok="#48ff6a",
    warn="#ffd000",
    danger="#ff5a54",
    view_bg="#000000",
    on_accent="#000000",
    accent_hover="#ffe14d",
    field="#000000",
    control="#000000",
    control_border="#ffffff",
    control_hover="#222222",
    control_pressed="#333333",
    selected="#333333",
    separator="#ffffff",
    knob="#ffffff",
)

PALETTES: Dict[str, Palette] = {
    p.name: p for p in (DARK, MIDNIGHT, LIGHT, HIGH_CONTRAST)
}
DEFAULT_PALETTE = "dark"
# Theme names offered to the user, in menu order. "system" is not a palette:
# it resolves to dark/light from the OS appearance (resolve_theme_name).
THEME_NAMES = ("system", "dark", "light", "midnight", "high_contrast")


def system_prefers_dark() -> bool:
    """True when the OS appearance is dark (Qt >= 6.5 colour scheme). Without
    a running Qt GUI app, or when the scheme is unknown, default to dark — the
    instrument's long-standing look."""
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication
        if QGuiApplication.instance() is None:
            return True
        scheme = QGuiApplication.styleHints().colorScheme()
        return scheme != Qt.ColorScheme.Light
    except Exception:
        return True


def resolve_theme_name(name: str) -> str:
    """Map a stored theme name to a concrete palette name (``system`` follows
    the OS appearance; unknown names fall back to dark)."""
    key = str(name or "").lower()
    if key == "system":
        return "dark" if system_prefers_dark() else "light"
    return key if key in PALETTES else DEFAULT_PALETTE


def get_palette(name: str) -> Palette:
    return PALETTES[resolve_theme_name(name)]


# --- Scales ---------------------------------------------------------------

class Space:
    """4-based spacing scale (px)."""
    xs = 4
    sm = 8
    md = 12
    lg = 16
    xl = 24
    xxl = 32


class Type:
    """Type scale (px) — macOS sizes: 11 caption, 13 body, 15/20/28 titles.

    The UI family is the platform system font, applied with tabular figures by
    :func:`system_ui_font` (so every changing number aligns without a mono
    face). ``mono_family`` is for code/log text only."""
    small = 11
    caption = 12
    body = 13
    label = 13
    title = 15
    heading = 20
    display = 28
    mono_family = '"Menlo", "SF Mono", "Consolas", monospace'
    sans_family = '"Helvetica Neue", "Segoe UI", sans-serif'


class Radius:
    card = 10
    control = 6
    small = 4


def system_ui_font(pixel_size: int = Type.body):
    """The platform UI font (SF on macOS) at ``pixel_size`` with tabular
    figures, or ``None`` without Qt. Set as the application font so QSS only
    has to supply sizes and weights."""
    try:
        from PySide6.QtGui import QFont, QFontDatabase
    except Exception:
        return None
    f = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    f.setPixelSize(pixel_size)
    try:  # Qt >= 6.7: OpenType features
        f.setFeature(QFont.Tag("tnum"), 1)
    except Exception:
        pass
    return f


# --- Stylesheet -----------------------------------------------------------

# Glyph-shape version — bump if any drawn icon geometry changes so cached PNGs
# from an older shape are not reused.
_ARROW_V = "v3"


def _ensure_arrow_icons(palette: Palette):
    """Render crisp chevron / checkmark PNGs for ``palette`` and return their
    file paths, or ``None`` when there is no live QApplication.

    Qt's stylesheet loader draws no arrow for the CSS border-triangle trick and
    ignores ``data:`` URIs (both verified empirically), so a real image file is
    the only reliable way to get clean glyphs. Icons are cached by colour under
    ``~/.dhm-reconstruction/icons`` so this is a no-op after the first theme
    apply. Headless/Qt-free callers (tests) get ``None`` and fall back to
    glyph-less controls.

    Keys: ``up``/``down`` (spin-box steppers, 9×6), ``chev`` (single chevron,
    11×7), ``updown`` (the macOS pop-up button double chevron, 7×11) and
    ``check`` (checkbox tick, drawn in ``on_accent``, 10×8).
    """
    try:
        from PySide6.QtWidgets import QApplication
        if QApplication.instance() is None:
            return None
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
    except Exception:
        return None

    import pathlib

    cache = pathlib.Path.home() / ".dhm-reconstruction" / "icons"
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    scale = 2  # rendered at 2x so Retina/HiDPI upscaling stays crisp

    def chevron(path, w, h, up, y0=0.0, y1=None):
        y1 = h if y1 is None else y1
        top, bot = y0 + 0.75, y1 - 0.75
        if up:
            path.moveTo(QPointF(0.75, bot))
            path.lineTo(QPointF(w / 2, top))
            path.lineTo(QPointF(w - 0.75, bot))
        else:
            path.moveTo(QPointF(0.75, top))
            path.lineTo(QPointF(w / 2, bot))
            path.lineTo(QPointF(w - 0.75, top))

    def draw_up(path, w, h):
        chevron(path, w, h, True)

    def draw_down(path, w, h):
        chevron(path, w, h, False)

    def draw_updown(path, w, h):
        chevron(path, w, h, True, 0, h * 0.42)
        chevron(path, w, h, False, h * 0.58, h)

    def draw_check(path, w, h):
        path.moveTo(QPointF(0.9, h * 0.52))
        path.lineTo(QPointF(w * 0.38, h - 1.0))
        path.lineTo(QPointF(w - 0.9, 1.0))

    muted, on_accent = palette.text_muted, palette.on_accent
    specs = {
        "up": (draw_up, 9, 6, muted),
        "down": (draw_down, 9, 6, muted),
        "chev": (draw_down, 11, 7, muted),
        "updown": (draw_updown, 7, 11, muted),
        "check": (draw_check, 10, 8, on_accent),
    }
    paths = {}
    for key, (draw, w, h, color) in specs.items():
        fp = cache / f"glyph-{key}-{color.lstrip('#')}-{_ARROW_V}.png"
        if not fp.exists():
            pm = QPixmap(w * scale, h * scale)
            pm.fill(Qt.transparent)
            pt = QPainter(pm)
            pt.setRenderHint(QPainter.Antialiasing)
            pt.scale(scale, scale)
            pen = QPen(QColor(color))
            pen.setWidthF(1.5)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            pt.setPen(pen)
            pt.setBrush(Qt.NoBrush)
            path = QPainterPath()
            draw(path, w, h)
            pt.drawPath(path)
            pt.end()
            if not pm.save(str(fp), "PNG"):
                return None
        paths[key] = str(fp).replace("\\", "/")
    return paths


def build_qss(palette: Palette) -> str:
    """Return a Qt stylesheet string for ``palette``.

    Kept in one place so a theme switch is a single ``setStyleSheet``.
    Widgets reference roles via the ``role`` dynamic property where they need
    accenting; everything else inherits these base rules. Fonts: the family
    comes from the application font (:func:`system_ui_font`); QSS sets only
    sizes/weights, so the platform face is never replaced by an alias list.
    """
    p = palette
    icons = _ensure_arrow_icons(p)
    if icons:
        # Quote the paths so a space in $HOME doesn't break the QSS url().
        spin_arrow_qss = (
            f"QSpinBox::up-arrow, QDoubleSpinBox::up-arrow "
            f'{{ image: url("{icons["up"]}"); width: 9px; height: 6px; }}\n'
            f"    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow "
            f'{{ image: url("{icons["down"]}"); width: 9px; height: 6px; }}'
        )
        combo_arrow_qss = (
            f"QComboBox::down-arrow "
            f'{{ image: url("{icons["updown"]}"); width: 7px; height: 11px; }}'
        )
        check_qss = (
            f"QCheckBox::indicator:checked, QGroupBox::indicator:checked "
            f'{{ image: url("{icons["check"]}"); }}'
        )
        menu_indicator_qss = (
            f"QToolButton::menu-indicator "
            f'{{ image: url("{icons["chev"]}"); width: 9px; height: 6px; '
            f"subcontrol-origin: padding; subcontrol-position: center right; "
            f"right: {Space.sm}px; }}"
        )
    else:
        # No QApplication (headless/pure): suppress the native arrow rather than
        # fall back to the border-trick, which renders as blank squares.
        spin_arrow_qss = (
            "QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, "
            "QSpinBox::down-arrow, QDoubleSpinBox::down-arrow "
            "{ width: 0; height: 0; }"
        )
        combo_arrow_qss = "QComboBox::down-arrow { width: 0; height: 0; }"
        check_qss = ""
        menu_indicator_qss = "QToolButton::menu-indicator { image: none; width: 0; }"
    return f"""
    QWidget {{
        background: {p.bg};
        color: {p.text};
        font-size: {Type.body}px;
    }}
    QMainWindow::separator {{ background: {p.bg}; width: 6px; height: 6px; }}
    QMainWindow::separator:hover {{ background: {p.separator}; }}
    /* Splitter handles (the central imaging grid dividers) — match the dock
       separators so the whole window divides consistently. */
    QSplitter::handle {{ background: {p.bg}; }}
    QSplitter::handle:horizontal {{ width: 6px; }}
    QSplitter::handle:vertical {{ height: 6px; }}
    QSplitter::handle:hover {{ background: {p.separator}; }}
    QToolTip {{ background: {p.surface_high}; color: {p.text};
                border: 1px solid {p.border}; border-radius: {Radius.control}px;
                padding: {Space.xs}px {Space.sm}px; }}

    QLabel {{ background: transparent; }}
    QLabel[role="muted"] {{ color: {p.text_muted}; }}
    QLabel[role="caption"] {{ color: {p.text_muted}; font-size: {Type.caption}px; }}
    QLabel[role="heading"] {{
        font-size: {Type.heading}px; font-weight: 600; color: {p.text};
    }}
    QLabel[role="mono"] {{ font-family: {Type.mono_family}; }}
    QLabel[role="readout"] {{ font-size: {Type.title}px; color: {p.text}; }}
    /* In-card section caption (one style everywhere, sentence case). */
    QLabel[role="section"] {{ color: {p.text_muted}; font-size: {Type.caption}px;
                              font-weight: 600; }}
    /* Status dot in the status bar: info / ok / warn / danger. */
    QLabel[role="dot"] {{ color: {p.text_muted}; }}
    /* Status-tinted labels (e.g. the AI health pill) — the ● dot + text
       colour signals connected/caution/error at a glance. */
    QLabel[role="ok"] {{ color: {p.ok}; }}
    QLabel[role="warn"] {{ color: {p.warn}; }}
    QLabel[role="danger"] {{ color: {p.danger}; }}

    /* Cards — Apple "inset grouped": a rounded surface with its caption
       sitting quietly above it, not a heavy titled frame. */
    QFrame[role="card"], QGroupBox {{
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: {Radius.card}px;
    }}
    QGroupBox {{
        margin-top: {Space.xl}px;
        padding: {Space.md}px {Space.md}px {Space.md}px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin; subcontrol-position: top left;
        left: {Space.xs}px; padding: 0 0 {Space.xs}px 0;
        color: {p.text_muted}; font-size: {Type.caption}px; font-weight: 600;
        background: transparent;
    }}
    /* Checkable group titles carry a checkbox — style it like a real
       QCheckBox so it stays visible on every theme (the native indicator
       vanished on the high-contrast black background). */
    QGroupBox::indicator {{
        width: 14px; height: 14px; border: 1px solid {p.control_border};
        border-radius: {Radius.small}px; background: {p.field};
    }}
    QGroupBox::indicator:hover {{ border-color: {p.accent}; }}
    QGroupBox::indicator:checked {{
        background: {p.accent}; border-color: {p.accent};
    }}
    /* A collapsed checkable group (property set in recon_panel) sheds its
       card frame so it reads as a disclosure row, not an empty bordered box. */
    QGroupBox[collapsed="true"] {{
        border: none; background: transparent;
        padding: 0 {Space.md}px; margin-top: {Space.lg}px;
    }}

    /* Docks — a quiet sidebar caption, like a macOS source-list header. */
    QDockWidget {{ titlebar-close-icon: none; color: {p.text_muted};
                   font-size: {Type.caption}px; font-weight: 600; }}
    QDockWidget::title {{
        background: {p.bg}; padding: {Space.sm}px {Space.md}px {Space.xs}px;
        text-align: left;
    }}
    QDockWidget::float-button {{ background: transparent; border: none;
                                 padding: 2px; }}
    QDockWidget::float-button:hover {{ background: {p.control_hover};
                                       border-radius: {Radius.small}px; }}

    /* Inputs — comfortable, consistent control height */
    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
        background: {p.field};
        border: 1px solid {p.control_border};
        border-radius: {Radius.control}px;
        padding: 2px {Space.sm}px;
        min-height: {Space.xl}px;
        selection-background-color: {p.accent};
        selection-color: {p.on_accent};
    }}
    QPlainTextEdit, QTextEdit {{ min-height: 0; padding: {Space.sm}px; }}
    QSpinBox, QDoubleSpinBox {{ padding-right: 2px; }}
    QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
        border: 1px solid {p.text_muted};
    }}
    /* Focus ring: 2 px accent, padding shrinks by 1 px so text never jumps. */
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 2px solid {p.accent}; padding: 1px 7px;
    }}
    QPlainTextEdit:focus, QTextEdit:focus {{
        border: 2px solid {p.accent}; padding: 7px;
    }}
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
    QComboBox:disabled {{ color: {p.text_muted}; background: {p.surface}; }}

    /* Steppers — part of the field, no divider; tint on hover only. */
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border; subcontrol-position: top right;
        width: 18px; border: none; background: transparent;
        border-top-right-radius: {Radius.control}px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border; subcontrol-position: bottom right;
        width: 18px; border: none; background: transparent;
        border-bottom-right-radius: {Radius.control}px;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background: {p.control_hover};
    }}
    QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
    QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {{
        background: {p.control_pressed};
    }}
    {spin_arrow_qss}
    QComboBox::drop-down {{
        subcontrol-origin: border; subcontrol-position: top right;
        width: 22px; border: none; background: transparent;
    }}
    {combo_arrow_qss}
    QComboBox QAbstractItemView {{
        background: {p.surface_high}; border: 1px solid {p.border};
        border-radius: {Radius.control}px; padding: {Space.xs}px;
        selection-background-color: {p.accent};
        selection-color: {p.on_accent};
        outline: none;
    }}

    /* Buttons — filled, borderless in dark, hairline in light. */
    QPushButton, QToolButton {{
        background: {p.control};
        border: 1px solid {p.control_border};
        border-radius: {Radius.control}px;
        padding: 3px {Space.md}px;
        min-height: {Space.xl}px;
        color: {p.text};
    }}
    QToolButton {{ min-height: 0; padding: 3px {Space.sm}px; }}
    /* Pull-down buttons: room on the right for the chevron. */
    QToolButton[popupMode="2"] {{ padding-right: {Space.xl}px; }}
    {menu_indicator_qss}
    QPushButton:hover, QToolButton:hover {{ background: {p.control_hover}; }}
    QPushButton:pressed, QToolButton:pressed {{ background: {p.control_pressed}; }}
    QPushButton:focus {{ border: 1px solid {p.accent}; }}
    QPushButton:disabled, QToolButton:disabled {{
        color: {p.text_muted}; background: {p.surface};
        border-color: {p.border};
    }}
    QPushButton:checked, QToolButton:checked {{
        background: {p.accent}; color: {p.on_accent}; border-color: {p.accent};
    }}
    QPushButton[role="primary"] {{
        background: {p.accent}; color: {p.on_accent};
        border: 1px solid {p.accent}; font-weight: 600;
    }}
    QPushButton[role="primary"]:hover {{
        background: {p.accent_hover}; border-color: {p.accent_hover};
    }}
    QPushButton[role="primary"]:pressed {{ background: {p.accent}; }}
    QPushButton[role="primary"]:disabled {{
        background: {p.surface_high}; color: {p.text_muted};
        border-color: {p.surface_high};
    }}
    /* Segmented control built from checkable buttons (toolbar mode picker):
       one track, the checked segment is the raised thumb. */
    QPushButton[segment] {{
        background: {p.surface_high}; border: 1px solid {p.surface_high};
        border-radius: 0; padding: 3px {Space.lg}px; color: {p.text};
        margin: 0;
    }}
    QPushButton[segment="first"] {{ border-top-left-radius: {Radius.control}px;
                                    border-bottom-left-radius: {Radius.control}px; }}
    QPushButton[segment="last"] {{ border-top-right-radius: {Radius.control}px;
                                   border-bottom-right-radius: {Radius.control}px; }}
    QPushButton[segment]:hover {{ background: {p.control_hover};
                                  border-color: {p.control_hover}; }}
    QPushButton[segment]:checked {{
        background: {p.selected}; color: {p.text};
        border: 1px solid {p.control_border}; border-radius: {Radius.control}px;
        font-weight: 600;
    }}
    QPushButton[role="danger"] {{ color: {p.danger}; }}
    QPushButton[role="danger"]:hover {{ background: {p.danger};
                                        border-color: {p.danger};
                                        color: {p.on_accent}; }}

    QCheckBox, QRadioButton {{ spacing: {Space.sm}px; background: transparent; }}
    QCheckBox::indicator, QRadioButton::indicator {{
        width: 14px; height: 14px; border: 1px solid {p.control_border};
        border-radius: {Radius.small}px; background: {p.field};
    }}
    QRadioButton::indicator {{ border-radius: 8px; }}
    QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
        border-color: {p.accent};
    }}
    QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
        background: {p.accent}; border-color: {p.accent};
    }}
    {check_qss}
    QRadioButton::indicator:checked {{
        border: 4px solid {p.accent}; background: {p.on_accent};
        width: 8px; height: 8px;
    }}

    /* Tabs — a macOS segmented control. Do NOT set an elide-inducing max
       width or per-tab font shrink; keep labels full ('Autofocus', not
       'Autof…'). drawBase off removes the grey base-line stubs either side. */
    QTabWidget::pane {{ border: none; }}
    QTabBar {{ qproperty-drawBase: 0; background: transparent; }}
    QTabBar::tab {{
        background: {p.surface_high}; color: {p.text};
        padding: 3px {Space.md}px; margin: {Space.sm}px 0 {Space.xs}px 0;
        border: 1px solid {p.surface_high};
        min-width: 48px;
    }}
    QTabBar::tab:first {{ border-top-left-radius: {Radius.control}px;
                          border-bottom-left-radius: {Radius.control}px; }}
    QTabBar::tab:last {{ border-top-right-radius: {Radius.control}px;
                         border-bottom-right-radius: {Radius.control}px; }}
    QTabBar::tab:only-one {{ border-radius: {Radius.control}px; }}
    QTabBar::tab:hover {{ background: {p.control_hover}; }}
    QTabBar::tab:selected {{
        background: {p.selected}; border: 1px solid {p.control_border};
        border-radius: {Radius.control}px; font-weight: 600;
    }}

    /* Tables / lists */
    QTableWidget, QTableView, QListWidget, QTreeWidget {{
        background: {p.surface}; border: 1px solid {p.border};
        border-radius: {Radius.control}px;
        gridline-color: {p.separator};
        alternate-background-color: {p.bg};
        outline: none;
    }}
    QListWidget::item, QTreeWidget::item {{ padding: {Space.xs}px; }}
    QListWidget::item:selected, QTreeWidget::item:selected,
    QTableWidget::item:selected {{ background: {p.accent}; color: {p.on_accent}; }}
    QHeaderView::section {{
        background: {p.surface}; color: {p.text_muted};
        border: none; border-bottom: 1px solid {p.separator};
        padding: {Space.xs}px {Space.sm}px;
        font-size: {Type.caption}px; font-weight: 600;
    }}

    /* Toolbar — the unified macOS title-bar strip. */
    QToolBar {{ background: {p.bg}; border: none;
                border-bottom: 1px solid {p.separator};
                padding: {Space.xs}px {Space.md}px; spacing: {Space.sm}px; }}
    QToolBar::separator {{ width: 1px; background: {p.separator};
                           margin: {Space.xs}px {Space.sm}px; }}

    /* Menus + status */
    QMenuBar {{ background: {p.bg}; border-bottom: 1px solid {p.separator}; }}
    QMenuBar::item {{ padding: {Space.xs}px {Space.sm}px; background: transparent;
                      border-radius: {Radius.small}px; }}
    QMenuBar::item:selected {{ background: {p.control_hover}; }}
    QMenu {{ background: {p.surface_high}; border: 1px solid {p.border};
             border-radius: {Radius.control}px; padding: {Space.xs}px; }}
    QMenu::item {{ padding: {Space.xs}px {Space.lg}px; border-radius: {Radius.small}px; }}
    QMenu::item:selected {{ background: {p.accent}; color: {p.on_accent}; }}
    QMenu::separator {{ height: 1px; background: {p.separator};
                        margin: {Space.xs}px {Space.sm}px; }}
    QStatusBar {{ background: {p.bg}; border-top: 1px solid {p.separator};
                  color: {p.text_muted}; font-size: {Type.caption}px; }}
    QStatusBar QLabel {{ font-size: {Type.caption}px; }}
    QStatusBar::item {{ border: none; }}

    /* Scrollbars — thin overlay-style thumbs */
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {p.control_hover}; border-radius: 3px;
                                   min-height: 32px; margin: 2px; }}
    QScrollBar::handle:vertical:hover {{ background: {p.text_muted}; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
    QScrollBar::handle:horizontal {{ background: {p.control_hover}; border-radius: 3px;
                                     min-width: 32px; margin: 2px; }}
    QScrollBar::handle:horizontal:hover {{ background: {p.text_muted}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

    /* Sliders — accent fill, white knob */
    QSlider::groove:horizontal {{ height: 4px; background: {p.surface_high};
                                  border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {p.accent}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ background: {p.knob}; width: 16px;
                                  border: 1px solid {p.control_border};
                                  margin: -7px 0; border-radius: 8px; }}
    QSlider::handle:horizontal:hover {{ border-color: {p.accent}; }}

    QProgressBar {{ background: {p.surface_high}; border: none;
                    border-radius: 3px; text-align: center;
                    min-height: 6px; max-height: 6px; color: transparent; }}
    QProgressBar::chunk {{ background: {p.accent}; border-radius: 3px; }}
    """
