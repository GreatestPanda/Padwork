"""How Padwork looks: colours, fonts and the hand-drawn parts of the window (the pad board, the strip, the waveform)."""
import os
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QEventPoint, QFont, QFontDatabase, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPixmap, QRadialGradient)
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

BENCH, PANEL, LINE = '#B4B8BA', '#C6CACB', '#9DA2A5'        # the grey the board lies on, so its colours read true
INK, SOFT = '#15181A', '#474D51'
DEVICE, WELL = '#1B1D1F', '#0E0F10'
RED = '#D4261C'
TEXT, NARROW = 'Barlow', 'Barlow Semi Condensed'


def load_fonts():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
    for f in os.listdir(d):
        if f.endswith('.ttf'):
            QFontDatabase.addApplicationFont(os.path.join(d, f))


def font(size, weight=QFont.Medium, family=TEXT):
    f = QFont(family)
    f.setPixelSize(max(6, int(round(size))))
    f.setWeight(weight)
    f.setHintingPreference(QFont.PreferNoHinting)
    return f


STYLE = f"""
* {{ font-family: "{TEXT}"; font-size: 14px; color: {INK}; }}
QMainWindow, QDialog, QWidget#bench {{ background: {BENCH}; }}
QToolTip {{ background: {DEVICE}; color: #F2F1EC; border: 0; padding: 5px 8px; font-size: 13px; }}
QPushButton {{ background: transparent; border: 1.5px solid {INK}; border-radius: 5px; padding: 6px 12px; font-weight: 500; }}
QPushButton:hover {{ background: rgba(0,0,0,26); }}
QPushButton:pressed, QPushButton:checked {{ background: {INK}; color: #F4F3EE; }}
QPushButton:disabled {{ color: {LINE}; border-color: {LINE}; }}
QPushButton:focus {{ outline: 0; border-color: #0A53C6; }}
QPushButton#main {{ background: {INK}; color: #F4F3EE; }}
QPushButton#main:hover {{ background: #2C3134; }}
QPushButton#main:disabled {{ background: {LINE}; color: {PANEL}; }}
QPushButton#flat {{ border: 0; padding: 4px 6px; color: {SOFT}; text-align: left; }}
QPushButton#flat:hover {{ color: {INK}; text-decoration: underline; }}
QPushButton#seg {{ border-radius: 0; border-right-width: 0; padding: 7px 14px; }}
QPushButton#segl {{ border-top-right-radius: 0; border-bottom-right-radius: 0; border-right-width: 0; padding: 7px 14px; }}
QPushButton#segr {{ border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 7px 14px; }}
QPushButton#tiny {{ border-width: 1px; border-radius: 0; border-right-width: 0; padding: 2px 8px; font-size: 13px; }}
QPushButton#tinyl {{ border-width: 1px; border-top-right-radius: 0; border-bottom-right-radius: 0; border-right-width: 0; padding: 2px 8px; font-size: 13px; }}
QPushButton#tinyr {{ border-width: 1px; border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 2px 8px; font-size: 13px; }}
QPushButton#small {{ border-width: 1px; padding: 2px 9px; font-size: 13px; }}
QPushButton#rec:checked {{ background: {RED}; border-color: {RED}; color: white; }}
QLabel#title {{ font-size: 25px; font-weight: 600; }}
QLabel#head {{ font-size: 17px; font-weight: 600; }}
QLabel#soft {{ color: {SOFT}; }}
QLabel#note {{ color: {SOFT}; font-size: 13px; }}
QLabel#bad {{ color: {RED}; }}
QLabel#song {{ font-size: 15px; font-weight: 600; }}
QListWidget {{ background: transparent; border: 0; outline: 0; }}
QListWidget::item {{ border: 0; padding: 0; margin: 0 0 2px 0; border-radius: 5px; }}
QListWidget::item:hover {{ background: rgba(255,255,255,50); }}
QListWidget::item:selected {{ background: {PANEL}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: 0; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: transparent; }}
QSlider::groove:horizontal {{ height: 3px; background: {SOFT}; border-radius: 1px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -6px 0; border-radius: 7px; background: {INK}; }}
QSlider::handle:horizontal:focus {{ background: #0A53C6; }}
QProgressBar {{ background: rgba(0,0,0,45); border: 0; border-radius: 2px; max-height: 4px; min-height: 4px; }}
QProgressBar::chunk {{ background: {INK}; border-radius: 2px; }}
QComboBox, QLineEdit {{ background: {PANEL}; border: 1px solid {SOFT}; border-radius: 4px; padding: 4px 8px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; selection-background-color: {INK}; selection-color: white; }}
QMenu {{ background: {PANEL}; border: 1px solid {SOFT}; padding: 4px; }}
QMenu::item {{ padding: 5px 18px; border-radius: 3px; }}
QMenu::item:selected {{ background: {INK}; color: white; }}
"""

# the big view: the same parts, made for fingers
BIG = """
QPushButton { font-size: 20px; border-radius: 7px; padding: 0 8px; min-height: 58px; }
QPushButton#seg, QPushButton#segl, QPushButton#segr { padding: 0 4px; }
QPushButton#seg { border-radius: 0; }
QPushButton#segl { border-top-right-radius: 0; border-bottom-right-radius: 0; }
QPushButton#segr { border-top-left-radius: 0; border-bottom-left-radius: 0; }
QPushButton#small { font-size: 17px; min-height: 42px; padding: 0 14px; }
QPushButton#flat { font-size: 17px; min-height: 30px; }
QLabel#title { font-size: 28px; }
QLabel#soft { font-size: 18px; }
QLabel#note, QLabel#bad { font-size: 16px; }
QLabel#song { font-size: 21px; }
QSlider { min-height: 40px; }
QSlider::groove:horizontal { height: 6px; border-radius: 3px; }
QSlider::handle:horizontal { width: 32px; height: 32px; margin: -13px 0; border-radius: 16px; }
QScrollBar:vertical { width: 14px; }
QScrollBar::handle:vertical { border-radius: 7px; min-height: 60px; }
"""

FROST = np.array([0.60, 0.59, 0.565])                        # an unlit pad in a normally lit room
EMPTY = np.array([0.255, 0.255, 0.25])


def lit(c, base=FROST):
    """what a frosted pad looks like with this much light behind it"""
    c = np.asarray(c, 'f8')
    v = (base + c * 2.15) / (1 + c.max() * 1.28)
    return QColor.fromRgbF(*[float(min(1, max(0, x))) for x in v])


def qc(rgb, a=1.0):
    return QColor.fromRgbF(*[float(min(1, max(0, x))) for x in rgb], a)


class PadBoard(QWidget):
    """the board on screen: shows exactly the lights the Launchpad shows, and can be played with the mouse or with fingers"""
    pressed, released, button, button_up, picked = Signal(int), Signal(int), Signal(int), Signal(int), Signal(int)

    def __init__(self):
        super().__init__()
        self.led = np.zeros((80, 3))
        self.items = [None] * 64
        self.top = [''] * 8
        self.side = ['Play', 'Restart', 'Slower', 'Original', 'Stop', 'Backing', 'Wait', 'Record']
        self.sel = None
        self.down = {}
        self.dim = False
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_AcceptTouchEvents)
        self._bg = None

    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(660, 660)

    def geometry_(self):
        s = min(self.width(), self.height()) - 4
        x0, y0 = (self.width() - s) / 2, (self.height() - s) / 2
        side = s * 0.085                                    # room for the words beside the round buttons
        c = (s - side) / 9.35
        return s, x0, y0, c, x0 + c * 0.28, y0 + side * 0.62 + c * 0.1

    def pad_rect(self, i):
        s, x0, y0, c, gx, gy = self.geometry_()
        r, k = divmod(i, 8)
        g = c * 0.055
        return QRectF(gx + k * c + g, gy + (r + 1) * c + g, c - 2 * g, c - 2 * g)

    def round_rect(self, i):
        s, x0, y0, c, gx, gy = self.geometry_()
        d = c * 0.56
        if i < 8:
            return QRectF(gx + i * c + (c - d) / 2, gy + (c - d) / 2 + c * 0.06, d, d)
        return QRectF(gx + 8 * c + (c - d) / 2, gy + (i - 7) * c + (c - d) / 2, d, d)

    def resizeEvent(self, e):
        self._bg = None

    def _background(self):
        r = self.devicePixelRatioF()
        pm = QPixmap(int(self.width() * r), int(self.height() * r))
        pm.setDevicePixelRatio(r)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        s, x0, y0, c, gx, gy = self.geometry_()
        body = QRectF(x0, y0, s, s)
        for k in range(7):                                  # it lies on the bench
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 13))
            p.drawRoundedRect(body.adjusted(-k * .5, k * .6, k * .5, 1 + k * .9), s * 0.016 + k, s * 0.016 + k)
        g = QLinearGradient(0, y0, 0, y0 + s)
        g.setColorAt(0, QColor('#25282A'))
        g.setColorAt(0.03, QColor(DEVICE))
        g.setColorAt(1, QColor('#161819'))
        p.setBrush(QBrush(g))
        p.drawRoundedRect(body, s * 0.016, s * 0.016)
        p.setPen(QColor('#D9D8D2'))
        p.setFont(font(c * 0.17, QFont.Medium, NARROW))
        for i in range(8):
            q = self.round_rect(i)
            p.drawText(QRectF(q.center().x() - c * 0.5, q.top() - c * 0.27, c, c * 0.24), Qt.AlignCenter,
                       QFontMetricsF(p.font()).elidedText(self.top[i], Qt.ElideRight, c * 0.98))
            q = self.round_rect(8 + i)
            p.drawText(QRectF(q.right() + c * 0.09, q.top(), x0 + s - q.right() - c * 0.09, q.height()), Qt.AlignVCenter | Qt.AlignLeft, self.side[i])
        p.end()
        return pm

    def set_items(self, items, top):
        self.items, self.top = items, top
        self._bg = None
        self.update()

    def set_leds(self, led):
        a = led / 63.0
        if np.abs(a - self.led).max() > 0.004:
            self.led = a.copy()
            self.update()

    def paintEvent(self, e):
        if self._bg is None:
            self._bg = self._background()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.drawPixmap(0, 0, self._bg)
        c = self.geometry_()[3]
        big = font(c * 0.205, QFont.DemiBold, NARROW)
        small = font(c * 0.17, QFont.Medium, NARROW)
        for i in range(64):                                 # light spilling onto the surface first
            v = self.led[i]
            m = v.max()
            if m > 0.32 and self.items[i] is not None:
                r = self.pad_rect(i)
                g = QRadialGradient(r.center(), c * 1.02)
                g.setColorAt(0.45, qc(v / m, 0.55 * (m - 0.3)))
                g.setColorAt(1, qc(v / m, 0))
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(g))
                p.drawRect(r.adjusted(-c * .5, -c * .5, c * .5, c * .5))
        for i in range(64):
            r = self.pad_rect(i)
            it = self.items[i]
            col = lit(self.led[i]) if it is not None else lit((0, 0, 0), EMPTY)
            p.setPen(QPen(QColor(0, 0, 0, 120), 1))
            p.setBrush(col)
            p.drawRoundedRect(r, c * 0.05, c * 0.05)
            if it is None:
                continue
            lum = 0.3 * col.redF() + 0.59 * col.greenF() + 0.11 * col.blueF()
            ink = QColor(INK) if lum > 0.33 else QColor('#FFFFFF')
            p.setPen(ink)
            words = it['label']
            t = r.adjusted(c * 0.055, c * 0.05, -c * 0.04, -c * 0.19)
            wide = QFontMetricsF(big).horizontalAdvance(words[0])
            f = big if wide <= t.width() else font(c * 0.205 * max(0.8, t.width() / wide * 0.98), QFont.DemiBold, NARROW)
            p.setFont(f)
            p.drawText(t, Qt.AlignLeft | Qt.AlignTop, QFontMetricsF(f).elidedText(words[0], Qt.ElideRight, t.width()))
            if len(words) > 1:
                p.setFont(small)
                p.drawText(t.adjusted(0, c * 0.215, 0, 0), Qt.AlignLeft | Qt.AlignTop,
                           QFontMetricsF(small).elidedText(words[1], Qt.ElideRight, t.width()))
            if it.get('clean') is not None:                 # the longer the bar, the cleaner the sound came out
                w = r.width() - c * 0.12
                y = r.bottom() - c * 0.095
                ink.setAlphaF(0.22)
                p.setPen(Qt.NoPen)
                p.setBrush(ink)
                p.drawRect(QRectF(r.left() + c * 0.06, y, w, c * 0.035))
                ink.setAlphaF(0.85)
                p.setBrush(ink)
                p.drawRect(QRectF(r.left() + c * 0.06, y, w * it['clean'] / 100, c * 0.035))
        if self.sel is not None:
            for i, it in enumerate(self.items):
                if it is not None and it['slot'] == self.sel:
                    p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(QColor('#FFFFFF'), max(2, c * 0.03)))
                    p.drawRoundedRect(self.pad_rect(i).adjusted(-c * .025, -c * .025, c * .025, c * .025), c * .07, c * .07)
        for i in range(16):
            r = self.round_rect(i)
            v = self.led[64 + i]
            on = v.max()
            ring = lit(v) if on > 0.02 else QColor('#8D8C87')
            p.setPen(QPen(ring, c * 0.055))
            p.setBrush(QColor(WELL) if on < 0.5 else qc(v * 0.35))
            p.drawEllipse(r)
            if i >= 8:                                      # the little triangle printed on each side button
                q = r.center()
                k = c * 0.085
                tri = QPainterPath()
                tri.moveTo(q.x() - k * .8, q.y() - k)
                tri.lineTo(q.x() + k * 1.1, q.y())
                tri.lineTo(q.x() - k * .8, q.y() + k)
                tri.closeSubpath()
                p.setPen(QPen(QColor('#E9E8E3'), 1.2))
                p.setBrush(Qt.NoBrush)
                p.drawPath(tri)
            else:
                p.setPen(QColor('#E9E8E3'))
                p.setFont(font(c * 0.2, QFont.DemiBold, NARROW))
                p.drawText(r, Qt.AlignCenter, str(i + 1) if self.top[i] else '')
        if self.dim:
            s, x0, y0, *_ = self.geometry_()
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(20, 22, 23, 150))
            p.drawRoundedRect(QRectF(x0, y0, s, s), s * 0.016, s * 0.016)
        p.end()

    def _at(self, pos):
        for i in range(64):
            if self.pad_rect(i).contains(pos):
                return 'pad', i
        for i in range(16):
            if self.round_rect(i).adjusted(-4, -4, 4, 4).contains(pos):
                return 'round', i
        return None, None

    def event(self, e):
        """several fingers at once; every finger holds its own pad"""
        t = e.type()
        if t not in (QEvent.TouchBegin, QEvent.TouchUpdate, QEvent.TouchEnd, QEvent.TouchCancel):
            return super().event(e)
        if t == QEvent.TouchCancel:
            for f in [k for k in self.down if isinstance(k, tuple)]:
                self._lift(f)
        for q in () if t == QEvent.TouchCancel else e.points():
            f = ('finger', q.id())
            if q.state() == QEventPoint.State.Released:
                self._lift(f)
                continue
            if q.state() == QEventPoint.State.Stationary:
                continue
            k, i = self._at(q.position())
            if k == 'pad' and self.items[i] is None:
                k = None
            first = q.state() == QEventPoint.State.Pressed
            if self.down.get(f) == (k, i) or (k == 'round' and not first):
                continue                                    # round buttons answer to a tap, not to a finger sliding by
            self._lift(f)
            if k == 'pad':
                self.down[f] = (k, i)
                if first:
                    self.picked.emit(self.items[i]['slot'])
                self.pressed.emit(i)
            elif k == 'round':
                self.down[f] = (k, i)
                self.button.emit(i)
        e.accept()
        return True

    def _lift(self, finger):
        k, i = self.down.pop(finger, (None, None))
        if k == 'pad':
            self.released.emit(i)
        elif k == 'round':
            self.button_up.emit(i)

    def mousePressEvent(self, e):
        k, i = self._at(e.position())
        if k == 'pad' and self.items[i] is not None:
            self.picked.emit(self.items[i]['slot'])
            if e.button() == Qt.LeftButton:
                self.down[e.button()] = i
                self.pressed.emit(i)
        elif k == 'round':
            self.down['round'] = i
            self.button.emit(i)

    def mouseReleaseEvent(self, e):
        i = self.down.pop(e.button(), None)
        if i is not None:
            self.released.emit(i)
        i = self.down.pop('round', None)
        if i is not None:
            self.button_up.emit(i)

    def mouseMoveEvent(self, e):
        k, i = self._at(e.position())
        self.setCursor(Qt.PointingHandCursor if k else Qt.ArrowCursor)
        if e.buttons() & Qt.LeftButton and k == 'pad' and self.down.get(Qt.LeftButton) not in (None, i) and self.items[i] is not None:
            self.released.emit(self.down[Qt.LeftButton])    # slide across the pads
            self.down[Qt.LeftButton] = i
            self.pressed.emit(i)
        elif not e.buttons() and k == 'pad' and self.items[i] is not None:
            QToolTip.showText(e.globalPosition().toPoint(), self.items[i]['tip'], self)


class Strip(QWidget):
    """the whole song, one lane per layer, every sound a mark where it plays"""
    seek, loop = Signal(float), Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.lanes, self.marks, self.length, self.pos = [], [], 1.0, 0.0
        self.range = None
        self.bars = None
        self.mine = set()
        self._bg = None
        self._from = None
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)

    LEFT = 92

    def set_song(self, lanes, marks, length, tempo):
        self.lanes, self.marks, self.length, self.bars = lanes, marks, max(length, 0.1), tempo
        self.setFixedHeight(max(110, min(218, 16 + 23 * len(lanes))))
        self.range = None
        self._bg = None
        self.update()

    def set_pos(self, t):
        if abs(t - self.pos) * self.width() / self.length > 0.4 or (t == 0) != (self.pos == 0):
            self.pos = t
            self.update()

    def x(self, t):
        return self.LEFT + (self.width() - self.LEFT - 10) * t / self.length

    def t(self, x):
        return float(np.clip((x - self.LEFT) / (self.width() - self.LEFT - 10), 0, 1)) * self.length

    def resizeEvent(self, e):
        self._bg = None

    def _paint_marks(self):
        r = self.devicePixelRatioF()
        pm = QPixmap(int(self.width() * r), int(self.height() * r))
        pm.setDevicePixelRatio(r)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(DEVICE))
        p.drawRoundedRect(self.rect(), 7, 7)
        n = max(1, len(self.lanes))
        h = (self.height() - 14) / n
        if self.bars:
            step = 240.0 / self.bars['bpm'] * 4
            t = self.bars['first']
            p.setPen(QPen(QColor(255, 255, 255, 20), 1))
            while t < self.length and step > 0.5:
                p.drawLine(QPointF(self.x(t), 6), QPointF(self.x(t), self.height() - 6))
                t += step
        for k, (name, col) in enumerate(self.lanes):
            y = 7 + k * h
            p.setPen(QColor('#E4E3DD') if name in self.mine else QColor('#A9ABAA'))
            p.setFont(font(13, QFont.DemiBold if name in self.mine else QFont.Medium, NARROW))
            p.drawText(QRectF(12, y, self.LEFT - 18, h), Qt.AlignVCenter | Qt.AlignLeft, name)
            if k:
                p.setPen(QPen(QColor(255, 255, 255, 16), 1))
                p.drawLine(QPointF(self.LEFT - 4, y), QPointF(self.width() - 10, y))
        p.setPen(Qt.NoPen)
        for lane, t, d, v, col, g in self.marks:
            y = 7 + lane * h + 2.5
            x = self.x(t)
            w = max(1.6, (self.x(t + d) - x) if d else 1.8)
            hh = 3.2 if d else max(4.0, (h - 5) * min(1.0, 0.35 + 0.65 * g))
            top = y + (h - 5 - hh) * (1 - v) if d else y + (h - 5 - hh) * 0.5
            p.setBrush(qc([0.25 + 0.75 * q for q in col], 0.35 + 0.65 * min(1.0, g)))
            p.drawRect(QRectF(x, top, w, hh))
        p.end()
        return pm

    def paintEvent(self, e):
        if self._bg is None:
            self._bg = self._paint_marks()
        p = QPainter(self)
        p.drawPixmap(0, 0, self._bg)
        if self.range:
            a, b = self.range
            p.fillRect(QRectF(self.x(a), 3, self.x(b) - self.x(a), self.height() - 6), QColor(255, 255, 255, 34))
            p.setPen(QPen(QColor('#FFFFFF'), 1.4))
            for q in (a, b):
                p.drawLine(QPointF(self.x(q), 3), QPointF(self.x(q), self.height() - 3))
        x = self.x(min(self.pos, self.length))
        p.setPen(QPen(QColor('#FFFFFF'), 2))
        p.drawLine(QPointF(x, 3), QPointF(x, self.height() - 3))
        p.end()

    def mousePressEvent(self, e):
        self._from = e.position().x()

    def mouseMoveEvent(self, e):
        if self._from is not None and abs(e.position().x() - self._from) > 7:
            a, b = sorted((self.t(self._from), self.t(e.position().x())))
            self.range = (a, b)
            self.update()

    def mouseReleaseEvent(self, e):
        if self._from is None:
            return
        if abs(e.position().x() - self._from) > 7 and self.range:
            a, b = self.range
            if self.bars:                                   # loops snap to the beat
                q = 60.0 / self.bars['bpm']
                f = self.bars['first']
                a, b = f + round((a - f) / q) * q, f + round((b - f) / q) * q
                b = max(b, a + q)
            self.range = (max(0, a), min(self.length, b))
            self.loop.emit(*self.range)
        else:
            self.seek.emit(self.t(e.position().x()))
        self._from = None
        self.update()


class Wave(QWidget):
    """the shape of one sound"""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(74)
        self.y, self.col = None, (1, 1, 1)

    def set(self, x, col):
        self.col = col
        if x is None or not x.shape[1]:
            self.y = None
        else:
            m = np.abs(x).max(0)
            k = max(1, len(m) // 280)
            m = m[:len(m) // k * k].reshape(-1, k).max(1)
            self.y = m / (m.max() + 1e-9)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(DEVICE))
        p.drawRoundedRect(self.rect(), 6, 6)
        if self.y is not None:
            w, h = self.width() - 16, self.height() - 14
            path = QPainterPath()
            n = len(self.y)
            path.moveTo(8, 7 + h / 2)
            for i, v in enumerate(self.y):
                path.lineTo(8 + w * i / max(1, n - 1), 7 + h / 2 * (1 - v ** .7))
            for i, v in reversed(list(enumerate(self.y))):
                path.lineTo(8 + w * i / max(1, n - 1), 7 + h / 2 * (1 + v ** .7))
            path.closeSubpath()
            p.setBrush(qc([0.2 + 0.8 * q for q in self.col]))
            p.drawPath(path)
        p.end()


class Meter(QWidget):
    """a plain bar for a score"""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(8)
        self.v = 0

    def set(self, v):
        self.v = v
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0, 40))
        p.fillRect(QRectF(0, 0, self.width() * self.v / 100, self.height()), QColor(INK))
        p.end()


def app_icon():
    pm = QPixmap(256, 256)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(DEVICE))
    p.drawRoundedRect(8, 8, 240, 240, 26, 26)
    cols = [(1, .05, .02), None, None, (0, .85, .95), None, (1, .78, 0), None, None, None, None, (.05, 1, .1), None, (.02, .12, 1), None, None, (1, .05, .75)]
    for i, c in enumerate(cols):
        r, k = divmod(i, 4)
        p.setBrush(lit(np.array(c) * 0.9) if c else lit((0, 0, 0)))
        p.drawRoundedRect(QRectF(29 + k * 51, 29 + r * 51, 45, 45), 6, 6)
    p.end()
    return pm
