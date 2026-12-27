"""The Padwork window: songs on the left, the board in the middle, layers and the chosen sound on the right."""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import numpy as np
from PySide6.QtCore import QByteArray, QLockFile, QObject, QSize, QStandardPaths, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton, QScrollArea,
                               QScroller, QSizePolicy, QSlider, QVBoxLayout, QWidget)
from . import engine as eng
from . import look
from . import pc
from .notes import name_of
from .board import Board, swap
from .song import COLOUR

SONGS = ('.mp3', '.m4a', '.wav', '.flac', '.ogg', '.opus', '.aac', '.wma', '.aif', '.aiff', '.mp4', '.m4p', '.webm', '.mka')
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEFT_LAYER, LEFT_SLOT, PIECE = 23, 1500, 4.0                # the "left over" track is played in 4-second pieces
MODES = (('listen', 'Listen', 'The app plays the song and lights up every pad as it sounds. You can play over it.'),
         ('along', 'Play along', 'You play the layers marked You. A pad glows brighter as its moment comes, and turns white when it is due.'),
         ('wait', 'Wait for me', 'The same, but the song stops at each of your pads until you press it.'))


def home():
    d = os.environ.get('PADWORK_HOME')
    if not d:
        d = os.path.join(os.environ.get('LOCALAPPDATA') or os.path.expanduser('~/.local/share'), 'Padwork')
    os.makedirs(d, exist_ok=True)
    return d


def clock(s):
    s = max(0, int(s))
    return f'{s // 60}:{s % 60:02d}'


def about(seconds):
    if seconds < 75:
        return 'about a minute left'
    if seconds < 5400:
        return f'about {round(seconds / 60)} min left'
    return f'about {seconds / 3600:.1f} hours left'


# ---------------------------------------------------------------- small parts

class Elide(QLabel):
    """a label that ends in ... when there is no room"""

    def __init__(self, text='', name=None):
        super().__init__(text)
        if name:
            self.setObjectName(name)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setFont(self.font())
        p.setPen(self.palette().color(self.foregroundRole()))
        p.drawText(self.rect(), Qt.AlignVCenter | Qt.AlignLeft, self.fontMetrics().elidedText(self.text(), Qt.ElideRight, self.width()))


def label(text='', name=None, wrap=False):
    q = QLabel(text)
    if name:
        q.setObjectName(name)
    q.setWordWrap(wrap)
    return q


def button(text, name=None, tip=None, on=None, check=False):
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    if tip:
        b.setToolTip(tip)
    b.setCheckable(check)
    b.setCursor(Qt.PointingHandCursor)
    if on:
        b.clicked.connect(lambda *_: on())
    return b


class Segments(QWidget):
    """a few buttons in a row, one of them chosen"""
    chosen = Signal(str)

    def __init__(self, options, small=False):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.small, self.b = small, {}
        self.group = QButtonGroup(self)
        for key, text, tip in options:
            b = button(text, tip=tip, check=True)
            self.group.addButton(b)
            b.clicked.connect(lambda *_, k=key: self.chosen.emit(k))
            h.addWidget(b)
            self.b[key] = b
        self.shape()

    def shape(self):
        vis = [b for b in self.b.values() if not b.isHidden()]
        n = 'tiny' if self.small else 'seg'
        for i, b in enumerate(vis):
            b.setObjectName(n if 0 < i < len(vis) - 1 else n + ('l' if i == 0 else 'r'))
            b.style().unpolish(b)
            b.style().polish(b)

    def show_only(self, keys):
        for k, b in self.b.items():
            b.setVisible(k in keys)
        self.shape()

    def set(self, key):
        self.group.setExclusive(False)
        for k, b in self.b.items():
            b.setChecked(k == key)
        self.group.setExclusive(True)


class Swatch(QWidget):
    def __init__(self, colour):
        super().__init__()
        self.c = look.lit(np.array(colour) * 0.95)
        self.setFixedSize(14, 14)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(self.c)
        p.drawRoundedRect(self.rect(), 3, 3)


class SongRow(QWidget):
    pressed = Signal()

    def __init__(self, title, sub):
        super().__init__()
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 7, 8, 7)
        v.setSpacing(1)
        h = QHBoxLayout()
        h.setSpacing(4)
        self.title = Elide(title, 'song')
        self.x = button('', 'flat')
        self.x.hide()
        self.x.clicked.connect(lambda *_: self.pressed.emit())
        h.addWidget(self.title, 1)
        h.addWidget(self.x)
        self.sub = label(sub, 'note', True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.hide()
        v.addLayout(h)
        v.addWidget(self.sub)
        v.addSpacing(3)
        v.addWidget(self.bar)


# ---------------------------------------------------------------- taking songs apart in the background

class Jobs(QObject):
    changed, ended = Signal(object), Signal(object)
    _line, _over = Signal(object, dict), Signal(object, int)

    def __init__(self, win):
        super().__init__()
        self.win, self.list, self.proc, self.now = win, [], None, None
        self._line.connect(self._heard)
        self._over.connect(self._finished)

    def add(self, path):
        if any(j['path'] == path and j['state'] in ('waiting', 'running') for j in self.list):
            return
        self.list = [j for j in self.list if j['path'] != path]
        self.list.append(dict(path=path, name=os.path.splitext(os.path.basename(path))[0], state='waiting', done=0.0, text='Waiting'))

    def start(self):
        if self.now is not None:
            return
        job = next((j for j in self.list if j['state'] == 'waiting'), None)
        if job is None:
            return
        s = self.win.set
        py = sys.executable
        if sys.platform == 'win32':
            p = os.path.join(os.path.dirname(py), 'python.exe')
            py = p if os.path.exists(p) else py
        stay = ['systemd-inhibit', '--what=idle:sleep', '--who=Padwork', '--why=Taking a song apart', '--mode=block']
        stay = stay if sys.platform != 'win32' and shutil.which(stay[0]) else []
        cmd = [py, '-u', '-m', 'padwork.worker', job['path'], s['boards'], '--data', os.path.join(home(), 'data')]
        if s['quick']:
            cmd.append('--quick')
        for f in s['samples']:
            cmd += ['--samples', f]
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
        log = open(os.path.join(home(), 'log.txt'), 'ab')
        try:
            self.proc = subprocess.Popen(stay + cmd, cwd=APP, stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL, env=env,
                                         creationflags=0x08000000 if sys.platform == 'win32' else 0, start_new_session=sys.platform != 'win32')
        except OSError as e:
            job.update(state='failed', text=f'Could not start: {e}')
            self.changed.emit(job)
            return
        finally:
            log.close()
        job.update(state='running', text='Starting', began=time.time(), error=None)
        self.now = job
        threading.Thread(target=self._read, args=(job, self.proc), daemon=True).start()
        self.changed.emit(job)

    def _read(self, job, p):
        for raw in p.stdout:
            try:
                m = json.loads(raw)
            except ValueError:
                continue
            self._line.emit(job, m)
        self._over.emit(job, p.wait())

    def _heard(self, job, m):
        if 'error' in m:
            job['error'] = m['error']
            return
        if 'note' in m:
            job['note'] = m['note']
            return
        if m.get('title'):
            job['name'] = m['title']
        if 'download' in m:
            job.update(text=m['step'], done=m['download'], loading=True)
        else:
            if job.pop('loading', False) or 'clock' not in job:
                job['clock'] = time.time()
            job['done'] = m.get('done', job['done'])
            left = m.get('left')
            if left is None and job['done'] > 0.08:
                left = (time.time() - job['clock']) * (1 - job['done']) / job['done']
            job['text'] = m['step'] + (f', {about(left)}' if left is not None and m['step'] != 'Done' else '')
        if m.get('folder'):
            job['folder'] = m['folder']
        self.changed.emit(job)

    def _finished(self, job, code):
        self.now = self.proc = None
        if job.get('stopped'):
            self.list = [j for j in self.list if j is not job]
        elif job.get('folder') and code == 0:
            self.list = [j for j in self.list if j is not job]
        else:
            job.update(state='failed', text=job.get('error') or 'Something went wrong. The details are in log.txt (Settings, Open data folder).')
        self.ended.emit(job)

    def _kill(self):
        if sys.platform == 'win32':                         # the program behind python.exe goes too
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(self.proc.pid)], creationflags=0x08000000, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.proc.kill()

    def remove(self, job):
        if job is self.now:
            job['stopped'] = True
            self._kill()
        else:
            self.list = [j for j in self.list if j is not job]
            self.changed.emit(None)

    def close(self):
        if self.proc:
            self.now['stopped'] = True
            self._kill()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass


# ---------------------------------------------------------------- settings

class Settings(dict):
    def __init__(self):
        music = QStandardPaths.writableLocation(QStandardPaths.MusicLocation) or os.path.expanduser('~')
        super().__init__(boards=os.path.normpath(os.path.join(music, 'Padwork')), device='', period=256, light=0.16, samples=[], quick=False, queue=[], window='', volume=0.9, demo=True, big=False)
        self.path = os.path.join(home(), 'settings.json')
        if sys.platform != 'win32' and not os.path.exists(self.path):    # the first start on a Steam Deck
            self['big'] = QApplication.primaryScreen().geometry().height() <= 800
        try:
            with open(self.path, encoding='utf-8') as f:
                self.update({k: v for k, v in json.load(f).items() if k in self and type(v) is type(self[k])})
        except (OSError, ValueError):
            pass

    def keep(self):
        try:
            with open(self.path + '.new', 'w', encoding='utf-8') as f:
                json.dump(self, f, indent=1)
            os.replace(self.path + '.new', self.path)
        except OSError:
            pass


class SettingsDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win, s = win, win.set
        self.setWindowTitle('Settings')
        self.setMinimumWidth(560)
        g = QGridLayout(self)
        g.setContentsMargins(24, 22, 24, 20)
        g.setHorizontalSpacing(20)
        g.setVerticalSpacing(10)
        g.setColumnStretch(1, 1)
        r = 0

        def row(name, w, note=None):
            nonlocal r
            g.addWidget(label(name), r, 0, Qt.AlignTop)
            g.addWidget(w, r, 1)
            if note:
                r += 1
                g.addWidget(label(note, 'note', True), r, 1)
            r += 1
            g.setRowMinimumHeight(r, 8)
            r += 1
        self.dev = QComboBox()
        self.dev.addItem('The one the computer uses')
        self.dev.addItems(win.engine.devices())
        self.dev.setCurrentText(s['device']) if s['device'] else None
        row('Play through', self.dev)
        self.per = QComboBox()
        for n, t in ((128, 'Quickest response'), (256, 'Normal'), (512, 'Safe'), (1024, 'Safest')):
            self.per.addItem(t, n)
        self.per.setCurrentIndex(max(0, self.per.findData(s['period'])))
        row('Response', self.per, 'Choose a safer one if the sound crackles.')
        self.light = QSlider(Qt.Horizontal)
        self.light.setRange(2, 60)
        self.light.setValue(int(s['light'] * 100))
        self.light.valueChanged.connect(lambda v: win.engine.L.pw_idle(win.engine.e, v / 100))
        row('Resting light', self.light, 'How bright a pad is while it is not playing.')
        self.quick = QCheckBox('Faster, a little less clean')
        self.quick.setChecked(s['quick'])
        row('Taking songs apart', self.quick)
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        self.own = QListWidget()
        self.own.setFixedHeight(72)
        self.own.setStyleSheet(f'background: {look.PANEL}; border-radius: 4px;')
        self.own.addItems(s['samples'])
        h = QHBoxLayout()
        h.addWidget(button('Add folder', 'small', on=self._add))
        h.addWidget(button('Remove', 'small', on=lambda: self.own.takeItem(self.own.currentRow())))
        h.addStretch()
        v.addWidget(self.own)
        v.addLayout(h)
        row('Your own samples', box, 'New songs are compared with these too, besides the built-in library.')
        self.where = Elide(s['boards'])
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.where, 1)
        h.addWidget(button('Change', 'small', on=self._folder))
        row('Keep boards in', box)
        h = QHBoxLayout()
        h.addWidget(button('Open data folder', 'flat', on=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(home()))))
        h.addStretch()
        h.addWidget(button('Cancel', on=self.reject))
        ok = button('Save', 'main', on=self.accept)
        ok.setDefault(True)
        h.addWidget(ok)
        g.addLayout(h, r, 0, 1, 2)

    def _add(self):
        d = QFileDialog.getExistingDirectory(self, 'Choose a folder with samples')
        if d:
            self.own.addItem(os.path.normpath(d))

    def _folder(self):
        d = QFileDialog.getExistingDirectory(self, 'Choose where boards are kept', self.where.text())
        if d:
            self.where.setText(os.path.normpath(d))
            self.where.update()

    def take(self):
        return dict(device='' if self.dev.currentIndex() == 0 else self.dev.currentText(), period=self.per.currentData(), light=self.light.value() / 100,
                    quick=self.quick.isChecked(), samples=[self.own.item(i).text() for i in range(self.own.count())], boards=self.where.text())


# ---------------------------------------------------------------- right side

def short(layer):
    return 'Backing' if layer == 'Backing vocals' else layer


class LayerRow(QWidget):
    changed, finer = Signal(str, str), Signal(str, bool)

    def __init__(self, name, note, colour, can_play, fine):
        super().__init__()
        self.name = name
        g = QGridLayout(self)
        g.setContentsMargins(0, 7, 0, 7)
        g.setHorizontalSpacing(9)
        g.setVerticalSpacing(4)
        g.setColumnStretch(1, 1)
        g.addWidget(Swatch(colour), 0, 0)
        t = Elide(short(name))
        t.setFont(look.font(15, look.QFont.DemiBold))
        g.addWidget(t, 0, 1)
        self.seg = Segments([('app', 'App', 'The app plays this layer'), ('you', 'You', 'You play this layer on the pads'),
                             ('off', 'Off', 'Leave this layer out')], True)
        self.seg.chosen.connect(lambda k: self.changed.emit(name, k))
        self.can = can_play
        g.addWidget(self.seg, 0, 2)
        self.note = Elide(note, 'note')
        g.addWidget(self.note, 1, 1, 1, 1 if fine is not None else 2)
        if fine is not None:
            voice = name in ('Vocals', 'Backing vocals')
            self.ch = Segments([('whole', 'Lines', 'One pad sings a whole line'), ('fine', 'Words', 'Every word has its own pad')] if voice else
                               [('whole', 'Chords', 'One pad plays everything that is struck at once'), ('fine', 'Notes', 'Every note has its own pad')], True)
            self.ch.set('fine' if fine else 'whole')
            self.ch.chosen.connect(lambda k: self.finer.emit(name, k == 'fine'))
            g.addWidget(self.ch, 1, 2, Qt.AlignRight)

    def show_mode(self, state, listening):
        you = self.can and not listening
        self.seg.b['app'].setText('App' if you else 'On')
        self.seg.show_only(('app', 'you', 'off') if you else ('app', 'off'))
        self.seg.set('app' if state == 'you' and not you else state)


class SoundPanel(QWidget):
    renamed, version, reveal, silent = Signal(int, str), Signal(int, str), Signal(int), Signal(int)

    def __init__(self):
        super().__init__()
        self.item = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(7)
        self.empty = label('Press a pad to see where its sound comes from and how clearly it stands out.', 'soft', True)
        v.addWidget(self.empty)
        self.box = QWidget()
        b = QVBoxLayout(self.box)
        b.setContentsMargins(0, 0, 0, 0)
        b.setSpacing(8)
        self.name = QLineEdit()
        self.name.setToolTip('Type to rename')
        self.name.setFont(look.font(17, look.QFont.DemiBold))
        self.name.editingFinished.connect(self._rename)
        self.wave = look.Wave()
        h = QHBoxLayout()
        self.words = label('', 'soft')
        self.score = label('')
        self.score.setFont(look.font(17, look.QFont.DemiBold))
        h.addWidget(self.words, 1)
        h.addWidget(self.score)
        self.meter = look.Meter()
        self.info = label('', 'note', True)
        self.ver = Segments([('song', 'From the song', 'The recording itself: every place in the song plays its own piece'),
                             ('repaired', 'Repaired', 'The song\'s own sound, with the buried parts filled in from the closest library sound'),
                             ('library', 'Library', 'The closest clean library sound, tuned to fit, at every place in the song')], True)
        self.ver.chosen.connect(lambda k: self.item is not None and self.version.emit(self.item['id'], k))
        self.why = label('', 'note', True)
        self.file = button('Show its file', 'flat', on=lambda: self.item is not None and self.reveal.emit(self.item['id']))
        for w in (self.name, self.wave):
            b.addWidget(w)
        b.addLayout(h)
        for w in (self.meter, self.info, self.ver, self.why):
            b.addWidget(w)
        b.addWidget(self.file, 0, Qt.AlignLeft)
        v.addWidget(self.box)
        v.addStretch()
        self.box.hide()

    def _rename(self):
        t = self.name.text().strip()
        if self.item is not None and t and t != self.item['name']:
            self.renamed.emit(self.item['id'], t)

    def clear(self):
        self.item = None
        self.box.hide()
        self.empty.show()

    def show_item(self, s, shape, board):
        self.item = s
        self.empty.hide()
        self.box.show()
        if not self.name.hasFocus():
            self.name.setText(s['name'])
        self.wave.y, self.wave.col = shape, s['colour']
        self.wave.update()
        c = s['clean']
        self.words.setText('Clean score')
        self.words.setToolTip('0 to 100: how much of what is heard at this sound\'s pitches and moments in the song is this sound')
        how = 'Stands out clearly' if c >= 65 else 'Clean' if c >= 45 else 'Some other sounds are close by' if c >= 25 else 'It is hidden behind other sounds in the song'
        self.score.setText(str(c))
        self.meter.set(c)
        n = s['plays']
        if board.old:
            t = ('Plays once' if n == 1 else f'Built from {n} places in the song') + f", {s['length']:.2f} s long."
            if 'notes' in s:
                t += ' Notes: ' + ', '.join(board.sounds[i]['name'].split(' ', 1)[-1] for i in s['notes']) + '.'
        else:
            t = 'Plays once' if n == 1 else f'Plays {n} times, each time with its own piece of the song'
            t += f", {s['length']:.2f} s long." if s['length'] < 10 else '.'
            if len(s.get('keys') or []) > 1:
                t += ' Notes: ' + ', '.join(name_of(k) for k in s['keys']) + '.'
        self.info.setText(f'{how}. {t}')
        have = ['song'] + [k for k in ('repaired', 'library') if k in s]
        self.ver.show_only(have)
        self.ver.setVisible(len(have) > 1)
        use = s.get('use', 'song')
        self.ver.set(use)
        m = s.get('library') or s.get('repaired')
        t = ''
        if m:
            t = f"Closest in the library: {m['name']}, {m['like']}% alike."
            if use == 'repaired':
                t += f" {s['repaired']['kept']}% is still the song's own sound."
        self.why.setText(t)
        self.why.setVisible(bool(t))


# ---------------------------------------------------------------- the window

class Window(QMainWindow):
    loaded, launchpad = Signal(object, str), Signal(int, str, str)

    def __init__(self, silent=False):
        super().__init__()
        self.set = Settings()
        self.engine = eng.Engine()
        self.silent = silent
        self.board = None
        self.page, self.mode, self.speed = 0, 'listen', 1.0
        self.state_ = {}
        self.left_on, self.backing = True, True
        self.take = None
        self.loading = False
        self.rows = {}
        self.boards = []
        self.loop_on = False
        self.orig = False
        self.link, self.before, self.deaf, self.ports, self.heard, self.lines = None, None, 0, '', '', 0
        self.bad_audio = False
        self.big, self.rows_, self.seen_boards = self.set['big'], [], None
        self._build()
        self.jobs = Jobs(self)
        self.jobs.changed.connect(self._job_changed)
        self.jobs.ended.connect(self._job_ended)
        self.loaded.connect(self._loaded)
        self.launchpad.connect(self._launchpad)
        for f in self.set['queue']:
            if os.path.exists(f):
                self.jobs.add(f)
        self.open_audio()
        self.engine.L.pw_idle(self.engine.e, self.set['light'])
        self.engine.L.pw_lights_start(self.engine.e)
        self.engine.send(eng.MASTER, 0, self.set['volume'])
        self._demo()
        self.refresh()
        self.show_page()
        self.apply()
        if self.boards:
            self.open_board(self.boards[0]['folder'])
        self.jobs.start()
        self.tick_ = QTimer(self)
        self.tick_.timeout.connect(self.tick)
        self.tick_.start(25)
        self.slow_ = QTimer(self)
        self.slow_.timeout.connect(self.slow)
        self.slow_.start(2000)
        QTimer.singleShot(50, self.slow)
        self.engine.watch(self.launchpad.emit)

    # ---- building the window

    def _build(self):
        self.setWindowTitle('Padwork')
        self.setWindowIcon(QIcon(look.app_icon()))
        self.setAcceptDrops(True)
        root = QWidget()
        root.setObjectName('bench')
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # songs
        self.left = QWidget()
        self.left.setFixedWidth(240)
        self.left_v = QVBoxLayout(self.left)
        self.left_v.setContentsMargins(16, 18, 14, 14)
        self.left_v.setSpacing(12)
        self.add_b = button('Add songs', 'main', 'You can also drop songs or folders anywhere in this window', self.choose)
        self.list = QListWidget()
        self.list.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.itemClicked.connect(self._row_clicked)
        self.list.setFocusPolicy(Qt.StrongFocus)
        self.list.itemActivated.connect(self._row_clicked)
        self.pad_note = label('', 'note', True)
        self.pad_note.linkActivated.connect(lambda _: self.pad_help())
        self.set_b = button('Settings', 'small', on=self.settings)
        self.big_b = button('Big view', 'small', 'Fills the screen, for touchscreens and small screens (F11)', lambda: self.set_big(not self.big))
        self.quit_b = button('Close', 'small', on=self.close)
        self.shelf = QWidget(root)                          # holds the parts that the current view does not show
        self.shelf.hide()
        h.addWidget(self.left)
        self.line_l = self._line()
        h.addWidget(self.line_l)

        # board
        mid = QWidget()
        self.mid_v = v = QVBoxLayout(mid)
        v.setSpacing(0)
        self.title = Elide('Padwork', 'title')
        self.sub = Elide('', 'soft')
        self.seg = Segments(MODES)
        self.seg.set('listen')
        self.seg.chosen.connect(self.set_mode)
        self.hint = Elide('', 'soft')
        self.pads = look.PadBoard()
        self.pads.pressed.connect(lambda i: self._pad(i, True))
        self.pads.released.connect(lambda i: self._pad(i, False))
        self.pads.button.connect(lambda i: self._round(i, True))
        self.pads.button_up.connect(lambda i: self._round(i, False))
        self.pads.picked.connect(self.pick)
        self.strip = look.Strip()
        self.strip.seek.connect(lambda s: self.engine.send(eng.SEEK, 0, s))
        self.strip.loop.connect(self._loop_range)
        self.strip.setToolTip('Click to jump, drag to loop a part')
        self.play_b = button('Play', 'main', 'Space', self.toggle_play)
        self.again_b = button('Restart', tip='Home', on=self.restart)
        self.time = label('0:00 / 0:00')
        self.time.setAlignment(Qt.AlignCenter)
        self.speed_l = label('Speed 100%', 'soft')
        self.speed_l.setMinimumWidth(80)
        self.speed_s = QSlider(Qt.Horizontal)
        self.speed_s.setRange(5, 20)
        self.speed_s.setValue(20)
        self.speed_s.setToolTip('Slows the song down without changing its pitch')
        self.speed_s.valueChanged.connect(lambda k: self.set_speed(k / 20))
        self.cmp_b = button('Compare', tip='Hold it down to hear the original song instead of the pads')
        self.cmp_b.pressed.connect(lambda: self.set_orig(True))
        self.cmp_b.released.connect(lambda: self.set_orig(False))
        self.loop_b = button('Loop', tip='Drag over the strip above to choose the part', check=True, on=self._loop_toggle)
        self.rec_b = button('Record', 'rec', 'Saves what you hear as a WAV file and what you press as a MIDI file', self.toggle_record, True)
        h.addWidget(mid, 1)
        self.side = QWidget()                               # only in the big view: songs and the main buttons, made for fingers
        self.side.setStyleSheet(look.BIG)
        self.side_v = QVBoxLayout(self.side)
        self.side_v.setContentsMargins(4, 14, 16, 14)
        self.side_v.setSpacing(12)
        h.addWidget(self.side)
        self.line_r = self._line()
        h.addWidget(self.line_r)

        # layers and the chosen sound
        self.right = right = QWidget()
        right.setFixedWidth(296)
        v = QVBoxLayout(right)
        v.setContentsMargins(18, 18, 16, 14)
        v.setSpacing(6)
        v.addWidget(label('Layers', 'head'))
        self.lay_box = QWidget()
        self.lay_v = QVBoxLayout(self.lay_box)
        self.lay_v.setContentsMargins(0, 0, 6, 0)
        self.lay_v.setSpacing(0)
        a = QScrollArea()
        a.setWidgetResizable(True)
        a.setFrameShape(QFrame.NoFrame)
        a.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        a.setWidget(self.lay_box)
        v.addWidget(a, 1)
        v.addSpacing(6)
        q = QFrame()
        q.setFixedHeight(1)
        q.setStyleSheet(f'background: {look.LINE};')
        v.addWidget(q)
        v.addSpacing(8)
        self.sound = SoundPanel()
        self.sound.setMinimumHeight(292)
        self.sound.renamed.connect(self._rename)
        self.sound.version.connect(self._version)
        self.sound.reveal.connect(self._reveal)
        v.addWidget(self.sound)
        h.addWidget(right)

        for key, f in ((Qt.Key_Space, self.toggle_play), (Qt.Key_Home, self.restart), (Qt.Key_Escape, self.stop)):
            QShortcut(QKeySequence(key), self, lambda f=f: None if isinstance(QApplication.focusWidget(), QLineEdit) else f())
        QShortcut(QKeySequence(Qt.Key_F11), self, lambda: self.set_big(not self.big))
        self.resize(1330, 900)
        self.pads.setFocusPolicy(Qt.StrongFocus)
        self.pads.setFocus()
        self._arrange()
        if self.set['window']:
            self.restoreGeometry(QByteArray.fromBase64(self.set['window'].encode()))

    def _arrange(self):
        """puts the same parts where the normal or the big view wants them"""
        def fill(box, *parts):
            while box.count():
                box.takeAt(0)
            for p in parts:
                if isinstance(p, int):
                    box.addSpacing(p) if p else box.addStretch()
                elif isinstance(p, tuple):
                    box.addWidget(p[0], p[1])
                else:
                    box.addWidget(p)

        def row(*parts, gap=8):
            q = QWidget()
            h = QHBoxLayout(q)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(gap)
            fill(h, *parts)
            return q
        big, old = self.big, self.rows_
        for w in (self.left, self.right, self.line_l, self.line_r):
            w.setVisible(not big)
        self.side.setVisible(big)
        any_ = 16777215                                     # Qt's word for "no limit"
        self.play_b.setFixedWidth(84) if not big else (self.play_b.setMinimumWidth(0), self.play_b.setMaximumWidth(any_))
        self.speed_s.setFixedWidth(84) if not big else (self.speed_s.setMinimumWidth(60), self.speed_s.setMaximumWidth(any_))
        self.time.setFont(look.font(21 if big else 15, look.QFont.DemiBold, look.NARROW))
        self.time.setStyleSheet('font-size: 21px;' if big else 'font-size: 15px;')
        self.time.setMinimumWidth(124 if big else 92)
        self.speed_l.setMinimumWidth(104 if big else 80)
        self.title.setFixedHeight(36 if big else 32)
        self.sub.setFixedHeight(24 if big else 20)
        self.big_b.setText('Small view' if big else 'Big view')
        for w in (self.strip, self.cmp_b, self.loop_b, self.rec_b, self.add_b, self.set_b) if big else (self.quit_b,):
            w.setParent(self.shelf)
        if big:
            self.rows_ = [row((self.play_b, 2), (self.again_b, 1), gap=10), row(self.time, 8, self.speed_l, (self.speed_s, 1), gap=6),
                          row(self.big_b, 0, self.quit_b)]
            self.mid_v.setContentsMargins(8, 8, 8, 8)
            fill(self.mid_v, (self.pads, 1))
            fill(self.side_v, self.title, self.sub, (self.list, 1), self.hint, self.seg, self.rows_[0], self.rows_[1], self.pad_note, self.rows_[2])
            fill(self.left_v)
            self.setMinimumSize(960, 560)
            QScroller.grabGesture(self.list.viewport(), QScroller.LeftMouseButtonGesture)
        else:
            self.rows_ = [row(self.seg, 4, (self.hint, 1)),
                          row(self.play_b, self.again_b, self.time, self.speed_l, self.speed_s, 0, self.cmp_b, self.loop_b, self.rec_b),
                          row(self.set_b, self.big_b, 0)]
            self.mid_v.setContentsMargins(22, 16, 22, 16)
            fill(self.mid_v, self.title, self.sub, 10, self.rows_[0], 10, (self.pads, 1), 12, self.strip, 12, self.rows_[1])
            fill(self.left_v, self.add_b, (self.list, 1), self.pad_note, self.rows_[2])
            fill(self.side_v)
            self.setMinimumSize(1250, 620)                  # what a 13 inch laptop leaves at 150%
            QScroller.ungrabGesture(self.list.viewport())
        for q in old:
            q.deleteLater()

    facts = []

    def _facts(self):
        if self.board:
            self.sub.setText(', '.join(self.facts[:-1] if self.big else self.facts))
            self.sub.update()

    def set_big(self, big):
        if big == self.big:
            return
        self.big = self.set['big'] = big
        self._arrange()
        self._facts()
        self.fit()
        self.refresh()
        self.pads.setFocus()

    def fit(self):
        """shows the window: the big view fills the screen, and the normal one takes all of a screen that is too small for it"""
        if self.big:
            if sys.platform != 'win32':                     # in the Deck's Gaming Mode nobody else takes care of the size
                self.setGeometry(self.screen().geometry())
            return self.showFullScreen()
        room, g = self.screen().availableGeometry(), self.normalGeometry()
        small = g.width() > room.width() or g.height() + 32 > room.height()
        self.setWindowState((self.windowState() & ~Qt.WindowFullScreen) | (Qt.WindowMaximized if small else Qt.WindowNoState))
        self.show()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.big:                                        # the board is square and as high as the screen; the rest belongs to the songs
            self.side.setFixedWidth(int(min(620, max(380, self.width() - self.height()))))

    def _line(self):
        q = QFrame()
        q.setFixedWidth(1)
        q.setStyleSheet(f'background: {look.LINE};')
        return q

    # ---- sound card and Launchpad

    def open_audio(self):
        e = self.engine
        if not self.silent and not e.devices():
            e.L.pw_audio_open(e.e, -1, self.set['period'], 0)
        d = e.devices()
        i = d.index(self.set['device']) if self.set['device'] in d else -1
        ok = e.open_audio(i, self.set['period'], self.silent)
        self.bad_audio = not ok
        return ok

    def slow(self):
        if self._boards_there() != self.seen_boards:
            self.refresh()
        was, q = self.bad_audio, self.engine.state()['quiet']
        if was or q > 3:                                    # the sound device went away: move to whatever there is now
            rate = self.engine.state()['rate']
            if self.open_audio() and self.engine.state()['rate'] != rate and self.board:
                self.open_board(self.board.folder)
        if was != self.bad_audio:
            self._note()

    def _launchpad(self, r, ports, heard):
        """the engine reports about the connection to the Launchpad: 1 = connected, 2 = the lights work but nothing has been heard yet,
        0 = not plugged in, -1 = another program is using it, -2 = other error"""
        if r != self.link:
            if self.link != 2:
                self.before = self.link
            self.lines = 0
            print(time.strftime('%Y-%m-%d %H:%M:%S'), pc.report(), flush=True)
        if r != self.link or (ports != self.ports and self.lines < 8):      # log.txt tells whenever something about it changes
            self.lines += 1
            print(time.strftime('%Y-%m-%d %H:%M:%S'), f'Launchpad {r}: {ports} {heard}', flush=True)
        self.deaf = self.deaf + 1 if r == 2 else 0
        new = r != self.link
        self.link, self.ports, self.heard = r, ports, heard
        if new or self.deaf == 5:
            self._note()
            self.paint_buttons()

    def _note(self):
        """the line below the board: is the Launchpad there, and does it work?"""
        if self.bad_audio:
            t = 'No sound device found. Plug in speakers or headphones, or choose one in Settings.'
        elif self.deaf > 4:
            t = ('The Launchpad lights up, but no presses arrive. Unplug it and plug it back in. '
                 f'<a href="help" style="color:{look.INK}">More help</a>')
        else:
            t = {None: '', 1: 'Launchpad connected',
                 2: 'The Launchpad went quiet. Connecting again.' if self.before == 1 else 'Launchpad found, checking the connection',
                 0: 'No Launchpad found yet. Plug it in, or play the pads on the screen.',
                 -1: 'The Launchpad is in use by another program. Close that program (Ableton, for example).'
                 }.get(self.link, 'The Launchpad did not answer. Unplug it and plug it back in.')
        self.pad_note.setText(t)

    def pad_help(self):
        """the lights work, but nothing comes back"""
        d = pc.makers_driver()
        again = '1. Unplug the Launchpad and plug it back in. Padwork notices that by itself.\n'
        if sys.platform != 'win32':
            why = 'The Launchpad takes lights from Padwork, but nothing comes back. Padwork keeps trying.'
            steps = again + '2. If that does not help, plug it straight into the device, or into a dock with its own power.'
        else:
            why = ('Windows sends lights to the Launchpad, but passes nothing back. That can happen after the PC has slept. '
                   'Padwork has closed the connection and opened it again, and keeps trying.')
            steps = again
            if d:
                steps += (f"2. If that does not help: this PC runs the Launchpad with a driver from {d['maker']} (version {d['version']}). With such drivers, "
                          'Windows 11 can throw every press away, and the Launchpad MK2 works without it. Open Windows Settings > Apps > Installed apps, '
                          'search for Novation, uninstall Novation USB Midi and plug the Launchpad in again.\n3. ')
            else:
                steps += '2. '
            steps += 'Close other programs that use MIDI, also browser tabs, and restart the PC.'
        q = QMessageBox(QMessageBox.NoIcon, 'Padwork', f'{why}\n\n{steps}\n\nIf it stays like this, the details show what the computer reports.', QMessageBox.Ok, self)
        copy = q.addButton('Copy details', QMessageBox.ActionRole)
        q.exec()
        if q.clickedButton() is copy:
            QApplication.clipboard().setText(f'{pc.report()}\n{self.ports}\n{self.heard}')

    # ---- the list of songs

    def _demo(self):
        """a small board that comes along, so there is something to play from the first minute"""
        src, there = os.path.join(APP, 'demo'), {os.path.basename(b['folder']): b for b in self.scan()}
        for n in sorted(os.listdir(src)) if os.path.isdir(src) else []:
            old = there.get(n) if n in there and there[n]['version'] < 2 and not there[n]['source'] else None       # an older Padwork left it
            if not old and (there or not self.set['demo']):
                continue
            to = os.path.join(self.set['boards'], n)
            try:
                shutil.rmtree(to + '.part', ignore_errors=True)
                shutil.copytree(os.path.join(src, n), to + '.part', copy_function=shutil.copyfile)
                to = swap(to + '.part', to)
                if old:                                     # it keeps its place in the list
                    os.utime(os.path.join(to, 'sounds'), (old['when'], old['when']))
            except OSError:
                traceback.print_exc()
        self.set['demo'] = False

    def scan(self):
        out = []
        try:
            names = os.listdir(self.set['boards'])
        except OSError:
            return []
        for n in names:
            if n.endswith(('.part', '.old')):
                continue
            p = os.path.join(self.set['boards'], n, 'board.json')
            try:
                when = os.path.getmtime(os.path.join(self.set['boards'], n, 'sounds'))
                with open(p, encoding='utf-8') as f:
                    b = json.load(f)
                if b.get('format') == 'padwork-board':
                    out.append(dict(folder=os.path.join(self.set['boards'], n), title=b['title'], artist=b['artist'], sounds=sum(not s.get('fine') for s in b['sounds']),
                                    covered=b['covered'], source=b.get('source', ''), version=b.get('version', 1), when=when))
            except (OSError, ValueError, KeyError):
                continue
        return sorted(out, key=lambda b: -b['when'])

    def _boards_there(self):
        """changes when a board is copied in or taken away outside Padwork"""
        try:
            return sorted((d.name, os.path.isdir(os.path.join(d.path, 'sounds')) and os.path.getsize(os.path.join(d.path, 'board.json')))
                          for d in os.scandir(self.set['boards']) if os.path.exists(os.path.join(d.path, 'board.json')))
        except OSError:
            return []

    def refresh(self):
        self.boards = self.scan()
        self.list.clear()
        self.rows = {}
        for j in self.jobs.list:
            self._row(SongRow(j['name'], ''), ('job', j))
        for b in self.boards:
            self._row(SongRow(b['title'], (b['artist'] + ', ' if b['artist'] else '') + f"{b['sounds']} sounds"), ('board', b))
        for j in self.jobs.list:
            self._job_changed(j)
        self._mark()
        self.seen_boards = self._boards_there()
        self.set['queue'] = [j['path'] for j in self.jobs.list if j['state'] in ('waiting', 'running')]
        self.set.keep()
        self._empty()

    def _row(self, w, data):
        it = QListWidgetItem()
        it.setData(Qt.UserRole, data)
        self.list.addItem(it)
        self.list.setItemWidget(it, w)
        it.setSizeHint(QSize(0, 74 if self.big else 56))
        if data[0] == 'job':
            self.rows[id(data[1])] = (w, it)
            w.pressed.connect(lambda j=data[1]: self._job_button(j))

    def _mark(self):
        for i in range(self.list.count()):
            it = self.list.item(i)
            k, d = it.data(Qt.UserRole)
            if k == 'board' and self.board and os.path.normcase(d['folder']) == os.path.normcase(self.board.folder):
                self.list.setCurrentItem(it)
                return
        self.list.setCurrentItem(None)

    def _job_changed(self, j):
        if j is None:
            return self.refresh()
        w, it = self.rows.get(id(j), (None, None))
        if w is None:
            return
        w.title.setText(j['name'])
        w.title.update()
        w.sub.setText(j['text'])
        w.sub.setObjectName('bad' if j['state'] == 'failed' else 'note')
        w.sub.style().unpolish(w.sub)
        w.sub.style().polish(w.sub)
        w.bar.setVisible(j['state'] == 'running')
        w.bar.setValue(int(j['done'] * 1000))
        w.x.setText({'running': 'Stop', 'waiting': 'Remove', 'failed': 'Try again'}[j['state']])
        w.x.show()
        width = self.list.viewport().width() - 18
        lines = w.sub.fontMetrics().boundingRect(0, 0, max(80, width), 400, Qt.TextWordWrap, j['text']).height()
        it.setSizeHint(QSize(0, (50 if self.big else 38) + lines + (10 if j['state'] == 'running' else 2)))
        if self.board is None:
            self._empty()

    def _job_button(self, j):
        if j['state'] == 'failed':
            j.update(state='waiting', text='Waiting', done=0.0, error=None)
            j.pop('folder', None)
            j.pop('clock', None)
            self._job_changed(j)
            self.jobs.start()
        else:
            self.jobs.remove(j)

    def _job_ended(self, j):
        self.refresh()
        if j.get('folder') and j['state'] == 'running':
            playing = self.board is not None and self.engine.state()['playing']
            if self.board is None or not playing or os.path.normcase(self.board.folder) == os.path.normcase(j['folder']):
                self.open_board(j['folder'])
        self.jobs.start()
        if j.get('note'):
            self.say(f"{j['name']}: {j['note']}")

    def _row_clicked(self, it):
        k, d = it.data(Qt.UserRole)
        if k == 'board' and (self.board is None or d['folder'] != self.board.folder):
            self.open_board(d['folder'])
        elif k == 'job':
            self._mark()

    def _menu(self, pos):
        it = self.list.itemAt(pos)
        if it is None:
            return
        k, d = it.data(Qt.UserRole)
        m = QMenu(self)
        if k == 'board':
            m.addAction('Open its folder', lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(d['folder'])))
            if os.path.exists(d['source']):
                m.addAction('Take it apart again', lambda: self.add([d['source']]))
            m.addAction('Move to the recycle bin', lambda: self._delete(d))
        else:
            m.addAction('Remove from the list', lambda: self.jobs.remove(d))
        m.exec(self.list.mapToGlobal(pos))

    def _delete(self, d):
        q = QMessageBox(QMessageBox.NoIcon, 'Padwork', f"Move the board of “{d['title']}” to the recycle bin?\n\nThe song file itself is not touched.",
                        QMessageBox.Cancel, self)
        q.addButton('Move to the recycle bin', QMessageBox.AcceptRole)
        q.exec()
        if q.buttonRole(q.clickedButton()) != QMessageBox.AcceptRole:
            return
        if self.board and self.board.folder == d['folder']:
            self.unload()
        from PySide6.QtCore import QFile
        if not QFile.moveToTrash(d['folder']):
            self.say('That folder could not be moved. Is a file in it open in another program?')
        self.refresh()

    def choose(self):
        f, _ = QFileDialog.getOpenFileNames(self, 'Add songs', QStandardPaths.writableLocation(QStandardPaths.MusicLocation),
                                            'Songs (' + ' '.join('*' + s for s in SONGS) + ');;All files (*)')
        self.add(f)

    def add(self, paths):
        found = []
        for p in paths:
            if os.path.isdir(p):
                for r, _, fs in os.walk(p):
                    found += [os.path.join(r, f) for f in sorted(fs) if f.lower().endswith(SONGS)]
            elif p.lower().endswith(SONGS):
                found.append(p)
        if paths and not found:
            return self.say('There are no songs in that. Padwork opens MP3, M4A, WAV, FLAC, OGG, WMA and AIFF files.')
        if len(found) > 30:
            q = QMessageBox(QMessageBox.NoIcon, 'Padwork', f'Take {len(found)} songs apart? They are done one after another, which can take a long time. '
                            'You can keep playing meanwhile, and stop any of them.', QMessageBox.Cancel, self)
            q.addButton(f'Add {len(found)} songs', QMessageBox.AcceptRole)
            q.exec()
            if q.buttonRole(q.clickedButton()) != QMessageBox.AcceptRole:
                return
        for f in found:
            self.jobs.add(os.path.normpath(f))
        if found:
            self.refresh()
            self.jobs.start()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def say(self, text):
        QMessageBox(QMessageBox.NoIcon, 'Padwork', text, QMessageBox.Ok, self).exec()

    def _empty(self):
        """what the middle says while no board is open"""
        if self.board is not None or self.loading:
            return
        j = self.jobs.now or next(iter(self.jobs.list), None)
        if j is None:
            self.title.setText('Add a song to start')
            self.sub.setText('Drop one anywhere in this window. Every sound in it gets its own pad.')
        elif j['state'] == 'failed':
            self.title.setText('That song did not work')
            self.sub.setText(j['text'])
        else:
            self.title.setText(j['name'])
            self.sub.setText('Its board opens here as soon as it is ready.')
        self.title.update()
        self.sub.update()

    # ---- opening a board

    def unload(self):
        self.keep_board()
        self.stop()
        self.engine.L.pw_clear(self.engine.e)
        self.board = None
        self.sound.clear()
        self.show_page()
        self._layers()
        self.strip.set_song([], [], 1, None)

    def keep_board(self):
        if self.board is not None:
            self.board.b['play'] = dict(layers=self.state_, fine=sorted(self.board.fine), left=self.left_on)
            try:
                self.board.keep()
            except OSError:
                pass

    def open_board(self, folder):
        if self.loading:
            self.after = folder
            return
        if self.take:
            self.toggle_record()
        self.unload()
        self.loading, self.after = True, None
        self.title.setText('Opening')
        self.sub.setText('')
        self.pads.dim = True
        self.pads.update()

        def work():
            try:
                b = Board(folder)
                p = b.b.get('play', {})
                b.fine = (set(p.get('fine', [])) | {k for k, v in p.get('chords', {}).items() if not v}) & b.finer
                b.load(self.engine)
                b.shapes = {s['id']: self._shape(b, s) for s in b.items}
                self._load_left(b)
                self.loaded.emit(b, '')
            except Exception as e:
                traceback.print_exc()
                self.loaded.emit(None, f'This board could not be opened: {e}')
        threading.Thread(target=work, daemon=True).start()

    def _shape(self, b, s):
        x = b.cache[s['id']][0]
        m = np.abs(x).max(0)
        k = max(1, len(m) // 260)
        m = m[:len(m) // k * k].reshape(-1, k).max(1)
        return m / (m.max() + 1e-9)

    def _load_left(self, b):
        """the original (for comparing) and the part of the song that no pad plays"""
        import soundfile as sf
        b.left, b.left_loud = [], 0.0
        p = os.path.join(b.folder, 'layers', 'Original.flac')
        if os.path.exists(p):
            x, r = sf.read(p, always_2d=True, dtype='float32')
            self.engine.sample(-1, x.T, r)
            whole = float((x ** 2).mean()) + 1e-12
        p = os.path.join(b.folder, 'layers', 'Left over.flac')
        if os.path.exists(p):
            x, r = sf.read(p, always_2d=True, dtype='int16')
            self.engine.pool(LEFT_LAYER, x)
            self.engine.sample(LEFT_SLOT, np.zeros((2, 64), 'f4'))
            self.engine.slot(LEFT_SLOT, 1.0, 1.0, False, 0.02, 0, LEFT_LAYER, (0, 0, 0))
            n = int(PIECE * r)
            b.left = [(k, 0.0, 1.0, LEFT_SLOT, [(LEFT_LAYER, k, k, min(n, len(x) - k))]) for k in range(0, len(x), n)]
            b.left_loud = float(((x[::7] / 32768.0) ** 2).mean()) / whole

    def _loaded(self, b, err):
        self.loading = False
        self.pads.dim = False
        if getattr(self, 'after', None):
            return self.open_board(self.after)
        if b is None:
            self._empty()
            self.say(err)
            return
        self.board = b
        p = b.b.get('play', {})
        self.state_ = {l: p.get('layers', {}).get(l, 'app') for l in b.layers}
        if 'layers' not in p:                               # to start with, the drums (or else the biggest layer) are yours
            size = {q['name']: q['sounds'] for q in b.b['layers']}
            self.state_['Drums' if 'Drums' in b.layers else max(b.layers, key=lambda l: size.get(l, 0))] = 'you'
        self.left_on = p.get('left', True)
        self.page = 0
        self.speed_s.setValue(20)
        self.loop_on = False
        self.loop_b.setChecked(False)
        self.engine.send(eng.LOOP, 0)
        self.engine.L.pw_score_reset(self.engine.e)
        self.title.setText(b.b['title'])
        t = b.b.get('tempo')
        bits = [b.b['artist']] if b.b['artist'] else []
        bits += [f"{sum(not s.get('fine') for s in b.sounds)} sounds"] + ([f"{t['bpm']:.0f} beats per minute"] if t else [])
        if b.old:
            bits.append('made by an older Padwork: right-click it in the list to take it apart again')
        else:
            bits += [f"the pads rebuild {b.b['covered']}% of the song"] + ([] if {'Vocals', 'Backing vocals'} & set(b.layers) else ['no vocals in it'])
        self.facts = bits
        self._facts()
        self.title.update()
        self.sub.update()
        self._layers()
        self._marks()
        self.apply()
        self.show_page()
        self.events()
        self._mark()

    def events(self):
        if self.board:
            self.engine.events(self.board.events() + self.board.left, self.board.length)

    def _marks(self):
        b = self.board
        lanes = [(short(l), (1, .30, 0) if l == 'Drums' else COLOUR.get(l, (.8, .8, .8))) for l in b.layers]
        by = {s['id']: s for s in b.items}
        keys = {l: [q for s in b.sounds if s['layer'] == l for q in (s.get('keys') or ([s['pitch']] if s.get('pitch') is not None else []))[:1]] for l in b.layers}
        lo, hi = {l: min(k or [0]) for l, k in keys.items()}, {l: max(k or [1]) for l, k in keys.items()}
        marks = []
        for t, i, g, d in b.places():
            s = by[i]
            l = s['layer']
            key = s['pitch'] if s.get('pitch') is not None else min(s['keys']) if s.get('keys') else None
            v = 0.5 if key is None else (key - lo[l]) / max(1, hi[l] - lo[l])
            marks.append((b.layers.index(l), t, 0 if l == 'Drums' else d or s['length'], v, s['colour'], g))
        self.strip.set_song(lanes, marks, b.length, b.b.get('tempo'))

    # ---- pads and pages

    def show_page(self):
        b = self.board
        side = ['Play', 'Restart', 'Slower', 'Original', 'Stop', 'Backing', 'Mode', 'Record']
        self.pads.side = side
        if b is None:
            self.pads.set_items([None] * 64, [''] * 8)
            self.engine.map([-1] * 64)
            self.paint_buttons()
            return
        pages = b.pages()
        self.page = min(self.page, len(pages) - 1)
        by = {s['id']: s for s in b.items}
        items = []
        for v in pages[self.page]['pads']:
            s = by.get(v)
            if s is None:
                items.append(None)
                continue
            w = s['name'].split(' ')
            if s['layer'] in ('Vocals', 'Backing vocals'):
                k = 1                                       # the first words of a line, on two rows
                while k < len(w) - 1 and len(' '.join(w[:k + 1])) < 9:
                    k += 1
                lab = [' '.join(w[:k]), ' '.join(w[k:])] if k < len(w) else [s['name']]
            elif s['layer'] in ('Drums', 'Effects') or len(w) == 1:
                lab = [s['name']] if len(s['name']) < 9 or len(w) == 1 else [w[0], ' '.join(w[1:])]
            else:
                lab = [' '.join(w[1:]), w[0]]
            tip = f"{s['name']}, clean score {s['clean']}, plays " + ('once' if s['plays'] == 1 else f"{s['plays']} times")
            items.append(dict(slot=v, label=lab, clean=s.get('clean'), tip=tip))
        self.pads.set_items(items, [short(p['name']) for p in pages] + [''] * (8 - len(pages)))
        self.engine.map(pages[self.page]['pads'])
        self.paint_buttons()

    def paint_buttons(self):
        c = np.zeros((16, 3))
        if self.board:
            for i, p in enumerate(self.board.pages()[:8]):
                col = (1, .30, 0) if p['layer'] == 'Drums' else COLOUR.get(p['layer'], (1, 1, 1))
                c[i] = np.array(col) * (1.0 if i == self.page else 0.12)
            on = self.engine.state()['playing']
            c[8] = (0.05, 1, 0.1) if on else (0.01, 0.16, 0.02)
            c[9] = (0.14, 0.14, 0.14)
            c[10] = (1, 0.7, 0) if self.speed < 1 else (0.14, 0.09, 0)
            c[11] = (0.1, 0.3, 1) if self.orig else (0.02, 0.05, 0.18)
            c[12] = (0.18, 0.01, 0.01)
            c[13] = (0.7, 0.7, 0.7) if self.backing else (0.08, 0.08, 0.08)
            c[14] = {'listen': (0.14, 0.14, 0.14), 'along': (0.05, 1, 0.1), 'wait': (1, 0.6, 0)}[self.mode]
            c[15] = (1, 0.02, 0.02) if self.take else (0.16, 0.01, 0.01)
        self.engine.buttons(c)

    def _pad(self, i, down):
        it = self.pads.items[i]
        if it is not None:
            self.engine.send(eng.HIT if down else eng.LIFT, it['slot'], 1.0, i)

    def pick(self, slot):
        self.pads.sel = slot
        self.pads.update()
        if self.board:
            s = self.board.items[slot]
            self.sound.show_item(s, self.board.shapes.get(slot), self.board)

    def _round(self, i, down):
        if i == 11:
            return self.set_orig(down)
        if not down or not self.board:
            return
        if i < 8:
            if i < len(self.board.pages()):
                self.page = i
                self.show_page()
        else:
            [self.toggle_play, self.restart, self._slower, None, self.stop, self._backing, self._next_mode, self.toggle_record][i - 8]()
        self.paint_buttons()

    def _slower(self):
        self.speed_s.setValue({20: 15, 15: 10, 10: 20}.get(self.speed_s.value(), 20))

    def _backing(self):
        self.backing = not self.backing
        self.apply()

    def _next_mode(self):
        self.set_mode({'listen': 'along', 'along': 'wait', 'wait': 'listen'}[self.mode])

    # ---- layers

    def _layers(self):
        while self.lay_v.count():
            w = self.lay_v.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        self.lay = {}
        if self.board is None:
            self.lay_v.addWidget(label('Drums, bass, vocals and every instrument show up here once a song is open.', 'soft', True))
            self.lay_v.addStretch()
            return
        info = {q['name']: q for q in self.board.b['layers']}
        for l in self.board.layers:
            q = info.get(l, dict(sounds=0, covered=0, colour=(.8, .8, .8)))
            what = {'Vocals': 'line', 'Backing vocals': 'line'}.get(l, 'sound') if not self.board.old else 'sound'
            note = f"{q['sounds']} {what}{'' if q['sounds'] == 1 else 's'}"
            r = LayerRow(l, note, (1, .30, 0) if l == 'Drums' else COLOUR.get(l, (.8, .8, .8)), True, l in self.board.fine if l in self.board.finer else None)
            r.changed.connect(self._layer)
            r.finer.connect(self._finer)
            self.lay_v.addWidget(r)
            self.lay[l] = r
        if self.board.left and self.board.left_loud > 10 ** -2.5:      # too faint to matter: it plays along without a switch
            r = LayerRow('Left over', 'What no pad plays', (.62, .62, .6), False, None)
            r.changed.connect(self._layer)
            self.lay_v.addWidget(r)
            self.lay['Left over'] = r
        self.lay_v.addStretch()

    def _layer(self, name, how):
        if name == 'Left over':
            self.left_on = how == 'app'
        else:
            self.state_[name] = how
        self.apply()

    def _finer(self, name, on):
        self.board.fine = self.board.fine | {name} if on else self.board.fine - {name}
        self.events()
        self.show_page()
        self._marks()

    def apply(self):
        """tells the engine who plays what"""
        e = self.engine
        along = self.mode != 'listen'
        e.send(eng.ALONG, along)
        e.send(eng.WAIT, self.mode == 'wait')
        if self.board is None:
            return
        for i, l in enumerate(self.board.layers):
            s = self.state_.get(l, 'app')
            you = along and s == 'you'
            e.send(eng.AUTO, i, 0 if you else 1)
            e.send(eng.MUTE, i, 1 if s == 'off' or (not self.backing and not you) else 0)
            self.lay[l].show_mode(s, not along)
        e.send(eng.MUTE, LEFT_LAYER, 0 if self.left_on and self.backing else 1)
        if 'Left over' in self.lay:
            self.lay['Left over'].show_mode('app' if self.left_on else 'off', True)
        self.strip.mine = {l for l, s in self.state_.items() if s == 'you'} if along else set()
        self.strip._bg = None
        self.strip.update()
        self.paint_buttons()

    # ---- the chosen sound

    def _rename(self, i, name):
        self.board.items[i]['name'] = name
        self.show_page()
        self.keep_board()

    def _version(self, i, kind):
        s = self.board.sounds[i]
        s['use'] = kind
        self.board.cache[i] = self.board.audio(s)
        self.board.put(self.engine, s, *self.board.cache[i])
        self.board.shapes[i] = self._shape(self.board, s)
        self.pick(i)
        self.events()
        self.keep_board()
        self.engine.send(eng.HIT, i, 1.0, -1)

    def _reveal(self, i):
        s = self.board.items[i]
        p = os.path.normpath(os.path.join(self.board.folder, self.board.version(s)['file']))
        if sys.platform == 'win32':
            subprocess.Popen(f'explorer /select,"{p}"')
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(p)))

    # ---- playing

    def set_mode(self, m):
        self.mode = m
        self.seg.set(m)
        self.engine.L.pw_score_reset(self.engine.e)
        self.apply()

    def toggle_play(self):
        if not self.board:
            return
        self.on, self.on_since = not self.on, time.time()
        if not self.on:
            self.engine.send(eng.PAUSE)
        else:
            if self.engine.state()['pos'] >= self.board.length - 0.05:
                self.engine.send(eng.SEEK, 0, 0)
            self.engine.L.pw_score_reset(self.engine.e)
            self.engine.send(eng.PLAY)

    def restart(self):
        self.engine.send(eng.SEEK, 0, self.strip.range[0] if self.loop_on and self.strip.range else 0)
        self.engine.L.pw_score_reset(self.engine.e)

    on, on_since = False, 0.0                               # what was asked for; the engine follows a few milliseconds later

    def stop(self):
        self.on, self.on_since = False, time.time()
        self.engine.send(eng.PAUSE)
        self.engine.send(eng.SILENCE)

    def set_speed(self, v):
        self.speed = v
        self.speed_l.setText(f'Speed {round(v * 100)}%')
        self.engine.send(eng.SPEED, 0, v)
        self.apply()

    def set_orig(self, on):
        self.orig = on
        self.engine.send(eng.ORIG, 0, 1.0 if on else 0.0)
        self.paint_buttons()

    def _loop_range(self, a, b):
        self.loop_on = True
        self.loop_b.setChecked(True)
        self.engine.send(eng.LOOP, 1, a, b)
        self.engine.send(eng.SEEK, 0, a)

    def _loop_toggle(self):
        self.loop_on = self.loop_b.isChecked()
        if self.loop_on and not self.strip.range:
            self.strip.range = (0.0, self.board.length if self.board else 1.0)
        r = self.strip.range or (0, 0)
        self.engine.send(eng.LOOP, self.loop_on, *r)
        if not self.loop_on:
            self.strip.range = None
        self.strip.update()

    def toggle_record(self):
        if self.take is None:
            if not self.board:
                self.rec_b.setChecked(False)
                return
            import soundfile as sf
            d = os.path.join(self.board.folder, 'takes')
            os.makedirs(d, exist_ok=True)
            k = 1
            while os.path.exists(os.path.join(d, f'Take {k}.wav')):
                k += 1
            p = os.path.join(d, f'Take {k}')
            self.engine.L.pw_record(self.engine.e, 1)
            self.take = (sf.SoundFile(p + '.wav', 'w', int(self.engine.state()['rate']), 2, 'PCM_24'), p, k)
        else:
            f, p, k = self.take
            self._drain()
            notes = self.engine.recorded()
            self.engine.L.pw_record(self.engine.e, 0)
            f.close()
            self.take = None
            self._take_midi(p, notes)
            self.hint.setText(f'Saved as Take {k} in the board\'s folder.')
            self.hint_until = time.time() + 6
        self.rec_b.setChecked(self.take is not None)
        self.paint_buttons()

    def _drain(self):
        while True:
            x = self.engine.captured()
            if not len(x):
                break
            self.take[0].write(x)

    def _take_midi(self, p, notes):
        from . import midifile
        if not notes:
            return
        by = {s['id']: s for s in self.board.items}
        pads = {}
        for t, i, g, d in notes:
            s = by.get(i)
            if s:
                pads.setdefault(i // 128, []).append((t, t + (d or min(s.get('length', 0.5), 0.5)), i % 128, 30 + 97 * min(1.0, g) ** 0.7))
        bpm = (self.board.b.get('tempo') or {}).get('bpm', 120)
        midifile.write(p + '.mid', [dict(name='Pads' if k == 0 else f'Pads {k + 1}', channel=k, notes=v) for k, v in sorted(pads.items())], bpm)

    hint_until = 0

    def tick(self):
        st = self.engine.state()
        self.pads.set_leds(self.engine.leds())
        self.strip.set_pos(st['pos'])
        for t, a in self.engine.poll():
            if t == 1 and self.pads.items[a] is not None:
                self.pick(self.pads.items[a]['slot'])
            elif t in (3, 4):
                self._round(a, t == 3)
        if self.take:
            self._drain()
        on = bool(st['playing'])
        if on != self.on and time.time() - self.on_since > 0.3:   # the song came to its end
            self.on = on
        if on != getattr(self, '_was', None):
            self._was = on
            self.play_b.setText('Pause' if on else 'Play')
            self.paint_buttons()
        L = self.board.length if self.board else 0
        self.time.setText(f"{clock(min(st['pos'], L))} / {clock(L)}")
        if time.time() > self.hint_until:
            if self.take:
                t = f"Recording {clock(st['rec_time'])}"
            elif self.mode == 'listen' or not self.board:
                t = ''
            else:
                n = st['hits'] + st['misses']
                mine = [l for l, s in self.state_.items() if s == 'you']
                if not mine:
                    t = 'Mark a layer with You to play it.'
                elif st['waiting']:
                    t = 'Your turn: press the white pad.'
                elif n:
                    e = st['early'] * 1000
                    t = f"{int(st['hits'])} of {int(n)} hit" + (f", {abs(e):.0f} ms {'late' if e > 0 else 'early'} on average" if self.mode == 'along' and st['hits'] > 3 else '')
                else:
                    t = 'You play: ' + ', '.join(mine) + '. Pads on this page only; the app plays the rest.'
            if t != self.hint.text():
                self.hint.setText(t)
                self.hint.update()

    # ---- settings and leaving

    def settings(self):
        d = SettingsDialog(self)
        if d.exec():
            new = d.take()
            sound = new['device'] != self.set['device'] or new['period'] != self.set['period']
            moved = new['boards'] != self.set['boards']
            self.set.update(new)
            self.set.keep()
            if sound:
                rate = self.engine.state()['rate']
                self.open_audio()
                if self.engine.state()['rate'] != rate and self.board:
                    self.open_board(self.board.folder)
            if moved:
                self.refresh()
        self.engine.L.pw_idle(self.engine.e, self.set['light'])

    def closeEvent(self, e):
        if self.jobs.now and not getattr(self, 'force', False):
            q = QMessageBox(QMessageBox.NoIcon, 'Padwork', f"“{self.jobs.now['name']}” is still being taken apart.\n\n"
                            'If you close Padwork now, it goes on from here the next time you open it.', QMessageBox.Cancel, self)
            q.addButton('Close', QMessageBox.AcceptRole)
            q.exec()
            if q.buttonRole(q.clickedButton()) != QMessageBox.AcceptRole:
                return e.ignore()
        if self.take:
            self.toggle_record()
        self.keep_board()
        self.set['queue'] = [j['path'] for j in self.jobs.list if j['state'] in ('waiting', 'running')]
        if not self.big:
            self.set['window'] = bytes(self.saveGeometry().toBase64()).decode()
        self.set.keep()
        self.tick_.stop()
        self.slow_.stop()
        self.jobs.close()
        self.engine.close()
        e.accept()


def main():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('Padwork')
    if sys.stderr is None or sys.stdout is None:            # started without a console: write problems to a file
        p = os.path.join(home(), 'log.txt')
        f = open(p, 'w' if os.path.exists(p) and os.path.getsize(p) > 2e6 else 'a', encoding='utf-8', buffering=1)
        sys.stdout = sys.stderr = f
    app = QApplication(sys.argv[:1])
    app.setApplicationName('Padwork')
    app.setDesktopFileName('padwork')                       # on Linux: which icon belongs to the window
    look.load_fonts()
    app.setStyle('Fusion')
    app.setFont(look.font(14))
    app.setStyleSheet(look.STYLE)
    lock = QLockFile(os.path.join(home(), 'open.lock'))
    lock.setStaleLockTime(0)
    if not lock.tryLock(300):
        QMessageBox(QMessageBox.NoIcon, 'Padwork', 'Padwork is already open.', QMessageBox.Ok).exec()
        return 0

    def oops(kind, value, tb):
        traceback.print_exception(kind, value, tb)
        QMessageBox(QMessageBox.NoIcon, 'Padwork', f'Something went wrong: {value}\n\nPadwork keeps running. The details are in log.txt in the data folder.',
                    QMessageBox.Ok).exec()
    sys.excepthook = oops
    w = Window(silent='--silent' in sys.argv)               # --silent: for trying things out without a sound device
    w.fit()
    songs = [a for a in sys.argv[1:] if os.path.exists(a)]
    if songs:
        w.add(songs)
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
