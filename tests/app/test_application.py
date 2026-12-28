"""The `datacook` GUI entry point (`application.main`)."""

import gc
import os
import subprocess
import sys
from typing import TYPE_CHECKING

from prettyqt.utils import guithreadgc
import pytest

from datacook.app import application, settings
from datacook.app.controllers import AppController
from datacook.app.settings import AppSettings


if TYPE_CHECKING:
    from collections.abc import Iterator
    import pathlib


MAIN = """
import gc
import sys
from prettyqt.qt import QtCore, QtWidgets
from prettyqt.utils import guithreadgc
from datacook.app import application
from datacook.app.settings import AppSettings

application.AppSettings.load = classmethod(lambda cls, path=None: AppSettings())
AppSettings.save = lambda self, path=None, *, base=None: None
qapp = QtWidgets.QApplication([])
seen = {}

def probe():
    seen["helper"] = guithreadgc.is_enabled()
    seen["automatic"] = gc.isenabled()
    seen["switch"] = sys.getswitchinterval()
    seen["frozen"] = gc.get_freeze_count() > 10_000  # the window, modules, classes
    for widget in QtWidgets.QApplication.topLevelWidgets():
        widget.close()
    qapp.quit()

QtCore.QTimer.singleShot(300, probe)
assert application.main(["datacook"]) == 0
assert seen == {"helper": True, "automatic": False, "switch": 0.001, "frozen": True}, seen
# workers may outlive exec(): collection stays on the GUI thread until the process exits
assert guithreadgc.is_enabled() and not gc.isenabled()
print("ok")
"""


def test_main_collects_garbage_on_the_gui_thread_only():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    result = subprocess.run(
        [sys.executable, "-c", MAIN], capture_output=True, text=True, env=env, timeout=120
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "ok" in result.stdout


def test_app_tests_collect_on_the_gui_thread(qapp):
    """`tests/app/conftest.py` switches the app tests over like `main` does."""
    assert guithreadgc.is_enabled()
    assert not gc.isenabled()


@pytest.fixture
def settings_file(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    path = tmp_path / "config" / "settings.json"
    monkeypatch.setattr(settings, "default_path", lambda: path)
    return path


@pytest.fixture
def saving_app(qapp, settings_file: pathlib.Path) -> Iterator[AppController]:
    """Saves each change, as in `application.main`."""
    app = AppController(settings=AppSettings())
    app.state.settings_changed.connect(lambda _s: app.save_settings())
    yield app
    application.set_language(app, None)
    app.close()


def test_settings_that_cannot_be_saved_are_reported_once(
    saving_app: AppController, settings_file: pathlib.Path
) -> None:
    """It was an uncaught error for each change, and the language stayed as it was."""
    settings_file.parent.write_text("a file in place of the folder")
    messages: list[str] = []
    saving_app.message_posted.connect(lambda m: messages.append(f"{m.level}: {m.text}"))
    saving_app.state.update_settings(recent_files=("a.datacook",))
    application.choose_language(saving_app, "de")
    assert saving_app.state.language == "de"
    assert len(messages) == 1
    assert messages[0].startswith("error: The settings cannot be saved")
    settings_file.parent.unlink()
    application.choose_language(saving_app, "en")
    assert AppSettings.load().recent_files == ("a.datacook",)
    assert AppSettings.load().language == "en"
