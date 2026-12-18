"""Look and small helpers shared by the desktop apps (FaceBlur and VideoCut)."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QApplication

from .i18n import tr

# crop shapes: (label, width / height; 0 = free)
ASPECTS = (("Free", 0.0), ("16:9", 16 / 9), ("9:16", 9 / 16), ("1:1", 1.0), ("4:3", 4 / 3), ("4:5", 4 / 5))

VIDEO_EXTS = "*.mp4 *.mov *.mkv *.avi *.m4v *.webm *.mts *.m2ts *.wmv"

# blue (same as the progress bars' highlight) only while it can be clicked
PRIMARY_STYLE = (
    "QPushButton { font-weight: bold; padding: 6px; }"
    "QPushButton:enabled { background: #3d78dc; color: white; border: 1px solid #2f63bd; border-radius: 3px; }"
    "QPushButton:enabled:hover { background: #4a86ea; }"
    "QPushButton:enabled:pressed { background: #2f63bd; }")


def video_filter() -> str:
    return f"{tr('Videos')} ({VIDEO_EXTS});;{tr('All files')} (*)"


def fmt_time(seconds: float) -> str:
    m, s = divmod(max(seconds, 0.0), 60)
    return f"{int(m)}:{s:04.1f}"


def transport_icon(kind: str, color: QColor) -> QIcon:
    """Player buttons drawn in one style: "play", "pause", "frame" (one frame
    on: triangle and bar), "second" (one second on: two triangles and bar);
    "back_..." is the mirror image."""
    px = QPixmap(44, 44)  # drawn at 2x, shown at 22x22
    px.fill(Qt.GlobalColor.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    if kind.startswith("back_"):
        kind = kind[5:]
        p.translate(44, 0)
        p.scale(-1, 1)

    def tri(x0, x1):  # pointing right, from x0 to x1
        p.drawPolygon(QPolygonF([QPointF(x0, 9), QPointF(x1, 22), QPointF(x0, 35)]))

    if kind == "play":
        tri(13, 35)
    elif kind == "pause":
        p.drawRoundedRect(QRectF(11, 9, 8, 26), 1.5, 1.5)
        p.drawRoundedRect(QRectF(25, 9, 8, 26), 1.5, 1.5)
    elif kind == "frame":
        tri(11, 29)
        p.drawRoundedRect(QRectF(29, 9, 5, 26), 1.5, 1.5)
    elif kind == "second":
        tri(5, 19)
        tri(18, 32)
        p.drawRoundedRect(QRectF(32, 9, 5, 26), 1.5, 1.5)
    p.end()
    return QIcon(px)


def turn_icon(clockwise: bool, color: QColor) -> QIcon:
    """A three-quarter circle with an arrowhead: turn the picture left or right."""
    px = QPixmap(40, 40)  # drawn at 2x, shown at 20x20
    px.fill(Qt.GlobalColor.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(color, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    if not clockwise:  # the mirror image
        p.translate(40, 0)
        p.scale(-1, 1)
    # arc from 3 o'clock going clockwise round to 12 o'clock (Qt angles run counterclockwise)
    p.drawArc(QRectF(7, 8, 26, 26), 0, -270 * 16)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    # arrowhead at 12 o'clock, pointing right = going clockwise
    p.drawPolygon(QPolygonF([QPointF(30, 8), QPointF(19, 1), QPointF(19, 15)]))
    p.end()
    return QIcon(px)


def dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    base, alt, text = QColor(37, 37, 40), QColor(45, 45, 50), QColor(225, 225, 225)
    for role, c in ((QPalette.ColorRole.Window, base), (QPalette.ColorRole.WindowText, text),
                    (QPalette.ColorRole.Base, QColor(28, 28, 30)), (QPalette.ColorRole.AlternateBase, alt),
                    (QPalette.ColorRole.Text, text), (QPalette.ColorRole.Button, alt),
                    (QPalette.ColorRole.ButtonText, text), (QPalette.ColorRole.ToolTipBase, alt),
                    (QPalette.ColorRole.ToolTipText, text), (QPalette.ColorRole.Highlight, QColor(61, 120, 220)),
                    (QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))):
        pal.setColor(role, c)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(110, 110, 110))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(110, 110, 110))
    app.setPalette(pal)
