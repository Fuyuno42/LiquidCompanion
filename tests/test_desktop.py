import os
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu

from liquidcompanion.behavior import ANCHORS, NAMES
from liquidcompanion.desktop import Pet
from liquidcompanion.features import STATES
from liquidcompanion.runtime import Brain, StateStore
from liquidcompanion.settings import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_pet_interaction_debug_and_render(app, model_path, tmp_path):
    brain = Brain(model_path)
    pet = Pet(brain, StateStore(tmp_path / "db"), Settings.load(ROOT / "config/default.toml"))
    pet.show()
    app.processEvents()
    assert pet.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    assert pet.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert pet.windowFlags() & Qt.WindowType.FramelessWindowHint
    QTest.mouseClick(pet, Qt.MouseButton.LeftButton, pos=QPoint(80, 60))
    assert pet.sampler.activity.interactions == 1
    pet.tick()
    assert pet.sampler.activity.interactions == 0
    start = pet.pos()
    QTest.mousePress(pet, Qt.MouseButton.LeftButton, pos=QPoint(50, 50))
    QTest.mouseMove(pet, QPoint(90, 55))
    QTest.mouseRelease(pet, Qt.MouseButton.LeftButton, pos=QPoint(90, 55))
    assert pet.pos() != start and pet.sampler.activity.interactions == 0

    def select(label):
        def activate():
            menu = app.activePopupWidget()
            if isinstance(menu, QMenu):
                action = next(item for item in menu.actions() if item.text() == label)
                menu.setActiveAction(action)
                QTest.keyClick(menu, Qt.Key.Key_Return)

        point = QPoint(50, 50)
        QTimer.singleShot(20, activate)
        pet.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point,
                                               pet.mapToGlobal(point)))

    select("保存当前状态")
    saved = brain.hidden.clone()
    brain.step([.8] * 7, 5.)
    select("恢复已保存状态")
    assert brain.hidden.equal(saved)
    pet.tick()
    select("开发者面板")
    assert pet.panel.isVisible()
    assert all(name in pet.panel.scores.text() for name in STATES)
    assert "暂无" not in pet.panel.details.toPlainText()
    frames = []
    for name, anchor in zip(NAMES, ANCHORS):
        brain.output = brain.output.new_tensor([anchor])
        assert brain.behavior == name
        img = pet.grab().toImage()
        frames.append(bytes(img.constBits()))
    assert len(set(frames)) == len(NAMES)
    pet.reset_state()
    assert brain.tau() is None
    pet.close()


def test_normal_entry_point(tmp_path):
    # Run a real event loop and close through the normal window close handler.
    code = """
import sys
def disallow_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise AssertionError("The offline application attempted network access")
sys.addaudithook(disallow_network)
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from liquidcompanion.__main__ import main
original = QApplication.exec
def run():
    QTimer.singleShot(1400, lambda: next(w for w in QApplication.topLevelWidgets()
                                        if w.windowTitle() == 'LiquidCompanion').close())
    return original()
QApplication.exec = staticmethod(run)
raise SystemExit(main())
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, "-c", code, "--state-dir", str(tmp_path)],
                   env=env, cwd=tmp_path, timeout=25, check=True)
    store = StateStore(tmp_path / "state.sqlite3")
    brain = Brain(Settings.load(ROOT / "config/default.toml").weights)
    assert store.restore(brain) and brain.hidden.abs().max() > 0
    store.close()
