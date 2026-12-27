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
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from padwork import app as A, engine as eng, look, pc  # noqa: E402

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
        for l in sorted(w.board.finer):
            a, pads = w.board.events(), [p['pads'] for p in w.board.pages()]
            w.lay[l].ch.b['fine'].click()
            self.assertNotEqual(w.board.events(), a, f'{l}: single notes or words are other events than chords or lines')
            self.assertNotEqual(pads, [p['pads'] for p in w.board.pages()], 'and they get pads of their own')
            w.lay[l].ch.b['whole'].click()
            self.assertEqual(w.board.events(), a)

    def test_lyrics(self):
        """the robot in the demo song sings four lines twice; the pads say what it sings"""
        w = self.w
        S = [s for s in w.board.sounds if s['layer'] == 'Vocals' and not s.get('fine')]
        self.assertTrue(any(s['plays'] == 2 for s in S), 'a line that comes back is one pad')
        self.assertTrue(any('song' in s['name'].lower() for s in S))
        shown = ' '.join(' '.join(q['label']) for q in w.pads.items if q).lower()
        self.assertIn('take the', shown)

    def test_the_pads_are_the_song(self):
        """played by the window's own engine, a board has to be the recording again"""
        w = self.w
        x = sf.read(os.path.join(w.board.folder, 'layers', 'Original.flac'), dtype='float32')[0].T
        w.engine.L.pw_audio_stop(w.engine.e)
        w.engine.send(eng.MASTER, 0, .4)
        w.engine.send(eng.PLAY)
        y = w.engine.render(x.shape[1]) / .4
        self.assertGreater(10 * np.log10((x ** 2).sum() / ((x - y) ** 2).sum()), 50)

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
        i = next(s['id'] for s in w.board.sounds if 'library' in s)
        w.pick(i)
        for v in ('library', 'song'):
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
        w.engine._over.set()                                # from here on the test plays the part of the engine
        w.engine._watch.join()
        app.processEvents()
        find, platform = pc.makers_driver, sys.platform
        say = lambda *states: [w._launchpad(r, f'try {i}', '') for i, r in enumerate(states)] and w.pad_note.text()
        self.assertIn('No Launchpad found', say(0))
        self.assertIn('checking the connection', say(2))
        self.assertIn('connected', say(1))
        self.assertIn('went quiet', say(2))
        self.assertIn('connected', say(1))
        self.assertNotIn('no presses arrive', say(2, 2, 2, 2))
        self.assertIn('no presses arrive', say(2))
        try:
            sys.platform = 'win32'
            pc.makers_driver = lambda: dict(maker='Novation', version='1.2')
            w.pad_note.linkActivated.emit('help')
            pc.makers_driver = lambda: None
            w.pad_note.linkActivated.emit('help')
        finally:
            pc.makers_driver, sys.platform = find, platform
        for t in self.said:
            self.assertIn('Unplug the Launchpad and plug it back in', t)
            self.assertIn('restart the PC', t)
        self.assertIn('uninstall Novation USB Midi', self.said[0])
        self.assertNotIn('Novation', self.said[1])
        self.assertIn('connected', say(2, 1))

    def test_fingers(self):
        """three fingers on three pads, one of them slides on, and a tap on a round button"""
        w, dev, did = self.w, QTest.createTouchDevice(), []
        w.pads.pressed.connect(lambda i: did.append(('down', i)))
        w.pads.released.connect(lambda i: did.append(('up', i)))
        w.pads.button.connect(lambda i: did.append(('round', i)))
        at = lambda i: w.pads.pad_rect(i).center().toPoint()
        a, b, c = [i for i in range(64) if w.pads.items[i]][:3]
        d = next(i for i in range(64) if w.pads.items[i] and i not in (a, b, c))
        QTest.touchEvent(w.pads, dev).press(1, at(a), w.pads).press(2, at(b), w.pads).commit()
        QTest.touchEvent(w.pads, dev).stationary(1).stationary(2).press(3, at(c), w.pads).commit()
        self.assertEqual(did, [('down', a), ('down', b), ('down', c)])
        QTest.touchEvent(w.pads, dev).stationary(1).move(2, at(d), w.pads).stationary(3).commit()
        self.assertEqual(did[3:], [('up', b), ('down', d)])
        QTest.touchEvent(w.pads, dev).release(1, at(a), w.pads).release(2, at(d), w.pads).release(3, at(c), w.pads).commit()
        self.assertEqual(sorted(did[5:]), sorted([('up', a), ('up', d), ('up', c)]))
        self.assertFalse(w.pads.down)
        w.move(-300, 0)                                     # the screen of the test is only 800 wide, and touches end at its edge
        run(.1)
        play = w.pads.round_rect(8).center().toPoint()
        QTest.touchEvent(w.pads, dev).press(4, play, w.pads).commit()
        QTest.touchEvent(w.pads, dev).release(4, play, w.pads).commit()
        run(.2)
        self.assertEqual(did[-1], ('round', 8))
        self.assertTrue(self.state()['playing'])

    def test_big_view(self):
        """the view for a Steam Deck: everything on its screen, and back again"""
        w = self.w
        w.set_big(True)
        self.assertTrue(w.isFullScreen())
        w.showNormal()                                      # the screen of the test is smaller than a Deck's
        w.resize(1280, 800)
        run(.3)
        self.assertGreater(w.pads.pad_rect(0).width(), 60, 'pads wide enough for a finger')
        for b in (w.play_b, w.again_b, w.speed_s, w.big_b, w.quit_b, w.list, w.seg, w.pad_note):
            self.assertTrue(b.isVisible())
            r = b.rect().translated(b.mapTo(w, b.rect().topLeft()))
            self.assertTrue(w.rect().contains(r), b)
        for b in (w.strip, w.rec_b, w.add_b, w.right):
            self.assertFalse(b.isVisible())
        w.toggle_play()
        run(.5)
        self.assertGreater(self.state()['pos'], .2)
        w.set_big(False)
        self.assertFalse(w.isFullScreen())
        self.assertTrue(w.isMaximized(), 'the screen is too small for the normal view')
        w.showNormal()
        w.resize(1330, 900)
        run(.3)
        for b in (w.strip, w.rec_b, w.add_b, w.right, w.play_b, w.seg):
            self.assertTrue(b.isVisible())
        self.assertFalse(w.quit_b.isVisible())

    def test_a_board_copied_in_by_hand(self):
        w = self.w
        n = len(w.boards)
        shutil.copytree(os.path.join(BOARDS, 'Demo groove'), os.path.join(BOARDS, 'From another computer'))
        run(2.6)
        self.assertEqual(len(w.boards), n + 1)

    def test_an_older_demo_is_renewed(self):
        """after an update the demo has the new sound, but keeps its place and what was recorded with it; nobody's own boards change"""
        self.w.close()
        for name, source in (('Demo groove', ''), ('My song', 'C:/my song.mp3')):
            f = os.path.join(BOARDS, name)
            shutil.rmtree(f, ignore_errors=True)
            os.makedirs(os.path.join(f, 'sounds'))
            os.makedirs(os.path.join(f, 'takes'))
            open(os.path.join(f, 'takes', 'mine.txt'), 'w').close()
            with open(os.path.join(f, 'board.json'), 'w') as g:
                json.dump(dict(format='padwork-board', version=1, title=name, artist='', length=1.0, covered=50, layers=[], sounds=[], events=[], pages=[], source=source), g)
        os.utime(os.path.join(BOARDS, 'Demo groove', 'sounds'), (1e9, 1e9))
        self.w = w = A.Window(silent=True)
        self.ready()
        with open(os.path.join(BOARDS, 'Demo groove', 'board.json'), encoding='utf-8') as g:
            self.assertEqual(json.load(g)['version'], 2)
        self.assertTrue(os.path.exists(os.path.join(BOARDS, 'Demo groove', 'takes', 'mine.txt')))
        with open(os.path.join(BOARDS, 'My song', 'board.json'), encoding='utf-8') as g:
            self.assertEqual(json.load(g)['version'], 1)
        self.assertEqual([os.path.basename(b['folder']) for b in w.boards], ['My song', 'Demo groove'])


def tearDownModule():
    shutil.rmtree(HOME, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
