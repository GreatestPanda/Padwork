"""Works the whole window without a person: nearly every button once, on the demo board, silently."""
import glob
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = tempfile.mkdtemp(prefix='padwork-test-')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ['PADWORK_HOME'] = os.path.join(HOME, 'home')
os.makedirs(os.environ['PADWORK_HOME'])
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from padwork import app as A, look, pc  # noqa: E402

BOARDS = os.path.join(HOME, 'boards')
app = QApplication.instance() or QApplication([])
look.load_fonts()
app.setStyle('Fusion')
app.setFont(look.font(14))
app.setStyleSheet(look.STYLE)


def run(seconds):
    t = time.time()
    while time.time() - t < seconds:
        app.processEvents()
        time.sleep(.01)


class Window(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(BOARDS, ignore_errors=True)
        shutil.copytree(os.path.join(ROOT, 'demo', 'Demo groove'), os.path.join(BOARDS, 'Demo groove'))
        with open(os.path.join(os.environ['PADWORK_HOME'], 'settings.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(boards=BOARDS), f)
        self.said = []
        A.QMessageBox.exec = lambda box: self.said.append(box.text()) or 0
        self.w = A.Window(silent=True)
        self.w.resize(1330, 900)
        self.w.show()
        self.ready()
        self.state = self.w.engine.state

    def tearDown(self):
        self.w.close()
        run(.2)

    def ready(self):
        t = time.time()
        while self.w.loading and time.time() - t < 60:
            run(.05)
        run(.3)

    def pads(self, test):
        return [i for i in range(64) if self.w.pads.items[i] and test(self.w.pads.items[i]['label'])]

    def test_playing(self):
        w, st = self.w, self.state
        self.assertTrue(w.board)
        w.toggle_play()
        run(1)
        self.assertGreater(st()['pos'], .6)
        w.toggle_play()
        run(.2)
        p = st()['pos']
        run(.3)
        self.assertEqual(st()['pos'], p, 'paused')
        w.restart()
        run(.1)
        self.assertEqual(st()['pos'], 0)
        w.speed_s.setValue(10)
        w.toggle_play()
        run(1)
        self.assertTrue(.25 < st()['pos'] < .7, 'half speed')
        w._loop_range(2.0, 3.0)
        run(3.2)
        self.assertTrue(2 <= st()['pos'] <= 3.02, 'inside the loop')

    def test_waits_for_the_white_pads(self):
        w, st = self.w, self.state
        w.set_mode('wait')
        w.restart()
        w.toggle_play()
        run(1.2)
        self.assertTrue(st()['waiting'])
        pos = st()['pos']
        seen = np.zeros((80, 3))
        for _ in range(20):
            run(.03)
            seen = np.maximum(seen, w.engine.leds())
        due = [i for i in range(64) if w.pads.items[i] and seen[i].min() > 40]
        self.assertTrue(due)
        for i in due:
            w._pad(i, True)
            run(.05)
            w._pad(i, False)
        run(.4)
        self.assertGreater(st()['pos'], pos)
        self.assertGreaterEqual(st()['hits'], len(due))

    def test_layers_and_chords(self):
        w = self.w
        w._layer('Bass', 'off')
        w._layer('Left over', 'off')
        run(.1)
        w.restart()
        w.toggle_play()
        run(1.5)
        bass = self.pads(lambda t: t[-1] == 'Bass')
        self.assertTrue(bass)
        self.assertLess(max(w.engine.leds()[i].max() for i in bass), 16, 'a layer that is off stays dark')
        a = len(w.board.events())
        w._chords('Keys', False)
        self.assertGreater(len(w.board.events()), a, 'single notes are more events than chords')

    def test_recording(self):
        w = self.w
        w.toggle_record()
        w.toggle_play()
        run(.5)
        kick = self.pads(lambda t: t[0] == 'Kick')[0]
        for _ in range(4):
            w._pad(kick, True)
            run(.15)
            w._pad(kick, False)
            run(.15)
        w.toggle_record()
        w.stop()
        takes = glob.glob(os.path.join(BOARDS, '*', 'takes', '*'))
        x, r = sf.read(next(t for t in takes if t.endswith('wav')))
        self.assertGreater(len(x) / r, 1)
        self.assertGreater(np.abs(x).max(), .05)
        self.assertTrue(any(t.endswith('mid') for t in takes))

    def test_remembers_changes(self):
        w = self.w
        i = next(s['id'] for s in w.board.sounds if 'repaired' in s)
        w.pick(i)
        for v in ('library', 'repaired', 'song'):
            w._version(i, v)
        w._rename(i, 'My sound: "x"/1')
        w._layer('Bass', 'you')
        w.open_board(w.boards[0]['folder'])
        self.ready()
        self.assertTrue(w.board.sounds[i]['name'].startswith('My sound'))
        self.assertEqual(w.board.sounds[i]['use'], 'song')
        self.assertEqual(w.state_['Bass'], 'you')

    def test_a_launchpad_that_is_not_heard(self):
        """the lights work but no press arrives: the window has to say so, and say what helps"""
        w = self.w
        real, find = w.engine.L, pc.makers_driver

        class Deaf:
            def __getattr__(self, name):
                return (lambda e: 2) if name in ('pw_midi_check', 'pw_midi_open') else getattr(real, name)
        w.engine.L = Deaf()
        try:
            w.slow()
            self.assertIn('Press any pad', w.pad_note.text())
            for _ in range(4):
                w.slow()
            self.assertIn('no presses arrive', w.pad_note.text())
            pc.makers_driver = lambda: dict(maker='Novation', version='1.2')
            w.pad_note.linkActivated.emit('help')
            pc.makers_driver = lambda: None
            w.pad_note.linkActivated.emit('help')
        finally:
            w.engine.L, pc.makers_driver = real, find
        self.assertIn('Uninstall the Novation USB driver', self.said[0])
        self.assertIn('restart the PC', self.said[1])
        w.slow()
        self.assertNotIn('no presses arrive', w.pad_note.text())


def tearDownModule():
    shutil.rmtree(HOME, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
