"""Vector character in logical Qt pixels, drawn entirely with local primitives."""

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

COLORS = {
    "Idle": "#a3d7cc",
    "Observe": "#a4cfe0",
    "Curious": "#b6b9e4",
    "Happy": "#ffc397",
    "Sleep": "#afbcd4",
    "Seek Interaction": "#f2b7ca",
}


def draw_character(widget, behavior, phase):
    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    ink = QColor("#273a42")
    outline = QPen(
        ink, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    )
    wave = math.sin(phase)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(32, 47, 49, 34))
    p.drawEllipse(QRectF(30, 104, 100, 10))
    p.translate(80, 89)
    if behavior == "Happy":
        p.translate(0, -abs(wave) * 9)
    elif behavior == "Curious":
        p.rotate(-7 + 3 * wave)
    elif behavior == "Sleep":
        p.scale(1.04, 0.81 + 0.02 * wave)
    else:
        p.translate(0, 2 * wave)
    p.setPen(outline)
    p.setBrush(QColor(COLORS[behavior]))
    body = QPainterPath(QPointF(-53, -10))
    body.cubicTo(-53, -30, -46, -39, -41, -61)
    body.quadTo(-39, -68, -21, -51)
    body.quadTo(-2, -57, 18, -50)
    body.quadTo(37, -68, 40, -61)
    body.cubicTo(43, -46, 56, -26, 53, -9)
    body.cubicTo(50, 20, 29, 20, 16, 16)
    body.quadTo(0, 19, -16, 16)
    body.cubicTo(-34, 24, -51, 15, -53, -10)
    p.drawPath(body)
    p.setBrush(ink)
    gaze = 5 * wave if behavior == "Observe" else 0
    for x in (-19, 19):
        if behavior in ("Happy", "Sleep"):
            arc = QPainterPath(QPointF(x - 5, -20))
            arc.quadTo(x, -28 if behavior == "Happy" else -13, x + 5, -20)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(arc)
        else:
            height = 12 if behavior == "Curious" else 8
            p.drawEllipse(QRectF(x - 3 + gaze, -24, 6, height))
    p.setBrush(Qt.BrushStyle.NoBrush)
    mouth = QPainterPath(QPointF(-5, -9))
    mouth.quadTo(0, -1 if behavior == "Happy" else -5, 5, -9)
    p.drawPath(mouth)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(248, 152, 148, 160))
    for x in (-31, 23):
        p.drawEllipse(QRectF(x, -13, 9, 4))
    p.setPen(outline)
    if behavior == "Happy":
        for x in (-58, 54):
            p.drawLine(QPointF(x, -30), QPointF(x + 3, -33 - 3 * wave))
    if behavior == "Seek Interaction":
        p.drawLine(QPointF(44, -7), QPointF(59, -20 + wave * 5))
    elif behavior == "Sleep":
        p.drawText(QPointF(46, -49 - wave * 2), "z Z")
    elif behavior == "Curious":
        p.drawText(QPointF(47, -48), "?")
    p.end()
