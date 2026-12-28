"""ProjectController on the real engine: project round trip, reader dialog, exports."""

import pathlib
import threading
from typing import TYPE_CHECKING

import pandas as pd
from prettyqt.qt import QtCore, QtGui, QtWidgets
import pytest

from datacook.app.controllers import AppController
from datacook.app.controllers.project import ProjectController
from datacook.app.mainwindow import MainWindow
from datacook.app.settings import AppSettings
from datacook.app.slots import SlotState
from datacook.app.widgets.readerdialog import ReaderDialog
from datacook.engine import notebooks, parser
from datacook.engine.formats import WriteCsv
from datacook.engine.ops import rows, sources
from tests.app.conftest import check_invariant


if TYPE_CHECKING:
    from collections.abc import Iterator

DATA = pd.DataFrame({"a": [3, 1, 2, 5], "b": ["x", "y", "z", "w"]})


@pytest.fixture
def real_app(qapp) -> Iterator[AppController]:
    settings = AppSettings(selection_debounce_ms=0, preview_debounce_ms=0, preview_rows=10)
    controller = AppController(settings=settings)
    yield controller
    controller.close()


@pytest.fixture
def ctl(real_app: AppController) -> ProjectController:
    return ProjectController(real_app)


@pytest.fixture
def csv_file(tmp_path: pathlib.Path) -> pathlib.Path:
    path = tmp_path / "data.csv"
    DATA.to_csv(path, index=False)
    return path


def _snapshot(app: AppController) -> list[tuple[object, ...]]:
    return [(n.id, n.record, n.parents, n.name, n.comment) for n in app.session.nodes()]


def test_project_save_new_open_round_trip(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"a": [3, 1, 2]}), name="raw")
    app.commands.add_node(rows.SortRows.record(by=["a"]), [root])
    branch = app.commands.add_node(rows.Head.record(n=2), [root])
    app.commands.set_comment(branch, "first two")
    assert ctl.dirty
    before = _snapshot(app)
    path = tmp_path / "project.datacook"
    assert ctl.save_as(path)
    assert not ctl.dirty
    assert ctl.path == path
    assert ctl.new()
    assert len(app.session) == 0
    assert ctl.path is None
    assert ctl.open(path)
    assert _snapshot(app) == before
    assert not ctl.dirty
    assert not app.commands.can_undo()
    assert app.state.current == before[-1][0]
    assert ctl.recent_files()[0] == str(path)


@pytest.mark.parametrize("suffix", [".datacook", ".csv", ".py", ".ipynb"])
def test_declining_overwrite_after_adding_suffix(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, suffix: str
) -> None:
    real_app.state.current = real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    ctl.ask_save_path = lambda _title, _filters: str(tmp_path / "sales")
    target = tmp_path / f"sales{suffix}"
    target.write_text("original")
    questions = []

    def decline(path: pathlib.Path) -> bool:
        questions.append(path)
        return False

    ctl.confirm_overwrite = decline
    save = {
        ".datacook": ctl.save_as,
        ".csv": lambda: ctl.export_data("csv", params=WriteCsv.Params()),
        ".py": ctl.export_script,
        ".ipynb": lambda: ctl.export_notebook("ipynb"),
    }
    assert not save[suffix]()
    assert questions == [target]
    assert target.read_text() == "original"
    assert ctl.path is None
    assert ctl.dirty


def test_overwrite_question_defaults_to_no(ctl: ProjectController, monkeypatch) -> None:
    def question(_parent, _title, text, _buttons, default):
        assert "sales.datacook" in text
        assert default == QtWidgets.QMessageBox.StandardButton.No
        return default

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", question)
    assert not ctl.confirm_overwrite(pathlib.Path("sales.datacook"))


def test_save_as_appends_extension_to_dotted_name_and_only_asks_for_changed_path(
    ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    chosen = tmp_path / "sales.2024"
    target = tmp_path / "sales.2024.datacook"
    target.write_text("original")
    ctl.ask_save_path = lambda _title, _filters: str(chosen)
    ctl.confirm_overwrite = lambda path: path == target
    assert ctl.save_as()
    assert ctl.path == target
    assert target.read_text() != "original"
    assert not chosen.exists()

    # The file dialog already checked this exact path.
    ctl.ask_save_path = lambda _title, _filters: str(target)
    ctl.confirm_overwrite = lambda _path: pytest.fail("unexpected second confirmation")
    assert ctl.save_as()


def test_export_preserves_compressed_extension(ctl: ProjectController, tmp_path, qtbot) -> None:
    ctl.app.state.current = ctl.app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    target = tmp_path / "sales.TSV.gz"
    ctl.ask_save_path = lambda _title, _filters: str(target)
    with qtbot.waitSignal(ctl.exported) as signal:
        assert ctl.export_data("csv", params=WriteCsv.Params())
    assert signal.args == [target]


def test_unsaved_changes_ask_before_discarding(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    asked: list[bool] = []

    def refuse() -> bool:
        asked.append(True)
        return False

    ctl.confirm_discard = refuse
    assert not ctl.new()
    assert len(real_app.session) == 1
    assert asked == [True]
    ctl.confirm_discard = lambda: True
    assert ctl.new()
    assert len(real_app.session) == 0


def test_open_invalid_project_reports_error(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "broken.datacook"
    path.write_text('{"format": "something else"}')
    messages = []
    real_app.message_posted.connect(messages.append)
    assert not ctl.open(path)
    assert messages[-1].level == "error"
    assert len(real_app.session) == 0


def test_failed_save_reports_error(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path
) -> None:
    """Also errors that are no `OSError`: Python refuses to write such a long number as text."""
    path = tmp_path / "project.datacook"
    real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    assert ctl.save_as(path)
    old = path.read_bytes()
    real_app.commands.add_node(sources.InlineData.record(data={"a": [10**5000]}))
    messages = []
    real_app.message_posted.connect(messages.append)
    assert not ctl.save()
    assert [m.level for m in messages] == ["error"]
    assert "project.datacook" in messages[0].text
    assert path.read_bytes() == old
    assert ctl.dirty


@pytest.mark.parametrize(
    "text",
    [
        '{"format": "wrong"}',
        "[]",
        "null",
        "not json",
        pytest.param("[" * 100_000 + "]" * 100_000, id="deep"),
        (
            '{"format": "datacook-project", "version": 1, "nodes": ['
            '{"id": "x", "op": "head", "params": {"n": 1}, "parents": ["missing"]}]}'
        ),
    ],
)
def test_failed_open_keeps_the_open_project(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, text: str
) -> None:
    app = real_app
    app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    good = tmp_path / "good.datacook"
    assert ctl.save_as(good)
    app.commands.add_node(rows.Head.record(n=1), [app.session.nodes()[0].id])
    before = _snapshot(app)
    bad = tmp_path / "bad.datacook"
    bad.write_text(text)
    messages = []
    app.message_posted.connect(messages.append)
    assert not ctl.open(bad)
    assert messages[-1].level == "error"
    assert _snapshot(app) == before
    assert ctl.path == good
    assert ctl.dirty  # the unsaved step is still unsaved
    assert app.commands.can_undo()


def test_reader_dialog_previews_and_adds_root(
    real_app: AppController, ctl: ProjectController, csv_file: pathlib.Path, qtbot
) -> None:
    assert "*.csv" in ctl.reader_filters()
    shown: list[pd.DataFrame] = []

    def run(dialog: QtWidgets.QDialog) -> bool:
        assert isinstance(dialog, ReaderDialog)
        qtbot.waitUntil(lambda: dialog.viewer.holder.df is not None, timeout=5000)
        shown.append(dialog.viewer.holder.df)
        return True

    ctl.exec_dialog = run
    node_id = ctl.open_data(csv_file)
    assert node_id is not None
    assert list(shown[0].columns) == ["a", "b"]
    assert len(shown[0]) == len(DATA)
    node = real_app.session.get(node_id)
    assert node is not None
    assert node.op_id == "read_csv"
    assert node.record.params.path == str(csv_file)  # ty: ignore[unresolved-attribute]
    assert real_app.state.current == node_id
    qtbot.waitUntil(lambda: real_app.nodes.slot.state == SlotState.READY, timeout=5000)
    check_invariant(real_app)
    real_app.commands.undo()
    assert node_id not in real_app.session


def test_open_data_unknown_format(real_app: AppController, ctl: ProjectController) -> None:
    messages = []
    real_app.message_posted.connect(messages.append)
    assert ctl.open_data("table.unknownext") is None
    assert messages[-1].level == "error"


def test_export_script_reproduces_frame(
    real_app: AppController, ctl: ProjectController, csv_file: pathlib.Path, tmp_path, qtbot
) -> None:
    app = real_app
    root = app.commands.add_node(sources.ReadCsv.record(path=str(csv_file)))
    step = app.commands.add_node(rows.FilterRows.record(expr="a > 1"), [root])
    leaf = app.commands.add_node(rows.SortRows.record(by=["a"], ascending=False), [step])
    app.state.current = leaf
    qtbot.waitUntil(lambda: app.nodes.slot.state == SlotState.READY, timeout=5000)
    script = tmp_path / "script.py"
    assert ctl.export_script(script)
    text = script.read_text()
    namespace: dict = {}
    exec(text, namespace)
    last = parser.parse(text, app.session.registry).steps[-1].output
    pd.testing.assert_frame_equal(namespace[last], app.session.materialize(leaf))


@pytest.mark.parametrize("writer_id", ["marimo", "ipynb"])
def test_export_notebook_round_trip(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, writer_id: str
) -> None:
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"a": [2, 1]}), name="Data")
    app.commands.add_node(rows.SortRows.record(by=["a"]), [root], comment="ascending")
    app.commands.add_node(rows.Head.record(n=1), [root])
    chosen = tmp_path / "analysis"
    ctl.ask_save_path = lambda _title, _filters: str(chosen)
    assert ctl.export_notebook(writer_id)
    target = chosen.with_suffix(".py" if writer_id == "marimo" else ".ipynb")
    text = target.read_text(encoding="utf-8")
    steps = notebooks.parse(text, app.session.registry, target.suffix)
    assert [(s.record, s.name, s.comment, s.parents) for s in steps] == [
        (n.record, n.name, n.comment, tuple(0 for _ in n.parents)) for n in app.session.nodes()
    ]


def test_export_notebook_needs_steps(real_app: AppController, ctl: ProjectController) -> None:
    messages = []
    real_app.message_posted.connect(messages.append)
    assert not ctl.export_notebook("marimo", "x.py")
    assert messages[-1].level == "warning"


def test_export_data_csv(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, qtbot
) -> None:
    app = real_app
    root = app.commands.add_node(sources.InlineData.record(data={"a": [1, 2], "b": ["x", "y"]}))
    app.state.current = root
    target = tmp_path / "out.csv"
    with qtbot.waitSignal(ctl.exported, timeout=5000):
        assert ctl.export_data("csv", target, WriteCsv.Params())
    assert pd.read_csv(target).to_dict("list") == {"a": [1, 2], "b": ["x", "y"]}


def test_file_menu_entries(real_app: AppController, qtbot) -> None:
    window = MainWindow(real_app, modules=("datacook.app.controllers.project",))
    qtbot.addWidget(window)
    texts = [a.text() for a in window.menu("file").actions() if a.text()]
    assert texts[:5] == [
        "&New project",
        "&Open project…",
        "Open &recent",
        "&Save project",
        "Save project &as…",
    ]
    assert window.findChild(ProjectController) is not None
    assert "&Import notebook or script…" in texts
    for writer_id in ("marimo", "ipynb"):
        assert window.findChild(QtGui.QAction, f"action-export-{writer_id}") is not None
    window.close()


def test_writer_params_dialog(real_app: AppController, ctl: ProjectController) -> None:
    ctl.exec_dialog = lambda _dialog: True
    assert ctl.ask_writer_params(WriteCsv, pathlib.Path("x.csv")) == WriteCsv.Params()
    ctl.exec_dialog = lambda _dialog: False
    assert ctl.ask_writer_params(WriteCsv, pathlib.Path("x.csv")) is None


def test_window_title_shows_project_and_dirty_marker(
    real_app: AppController, tmp_path: pathlib.Path, qtbot
) -> None:
    window = MainWindow(real_app, modules=("datacook.app.controllers.project",))
    qtbot.addWidget(window)
    ctl = window.project
    assert isinstance(ctl, ProjectController)
    assert window.windowTitle() == "Untitled - DataCook"
    real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    assert window.windowTitle() == "Untitled* - DataCook"
    assert ctl.save_as(tmp_path / "demo.datacook")
    assert window.windowTitle() == "demo.datacook - DataCook"
    real_app.commands.undo()
    assert window.windowTitle() == "demo.datacook* - DataCook"
    ctl.confirm_discard = lambda: True
    assert ctl.new()
    assert window.windowTitle() == "Untitled - DataCook"
    ctl.ask_save_changes = pytest.fail  # clean: closes without asking
    assert window.close()


@pytest.mark.parametrize(
    ("choice", "closes", "saved"),
    [("cancel", False, False), ("discard", True, False), ("save", True, True)],
)
def test_close_asks_to_save_unsaved_changes(
    real_app: AppController, tmp_path: pathlib.Path, qtbot, choice, closes, saved
) -> None:
    window = MainWindow(real_app, modules=("datacook.app.controllers.project",))
    qtbot.addWidget(window)
    ctl = window.project
    assert isinstance(ctl, ProjectController)
    target = tmp_path / "p.datacook"
    ctl.ask_save_path = lambda _title, _filters: str(target)
    asked: list[bool] = []

    def ask() -> str:
        asked.append(True)
        return choice

    ctl.ask_save_changes = ask  # ty: ignore[invalid-assignment]
    window.show()
    real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    assert window.close() is closes
    assert asked == [True]
    assert target.exists() is saved


def test_late_teardown_does_not_touch_the_deleted_undo_stack(real_app, qtbot) -> None:
    """QUndoStack's destructor emits cleanChanged; the title must not query the stack."""
    import shiboken6

    window = MainWindow(real_app, modules=())
    qtbot.addWidget(window)
    real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    assert window.windowTitle().startswith("Untitled*")
    shiboken6.delete(real_app.commands)  # deletes the stack (dirty -> cleanChanged)
    assert window.windowTitle() == "Untitled - DataCook"


def test_command_line_paths(real_app: AppController, tmp_path, csv_file, qtbot) -> None:
    from datacook.app.application import open_paths

    window = MainWindow(real_app, modules=("datacook.app.controllers.project",))
    qtbot.addWidget(window)
    ctl = window.project
    assert isinstance(ctl, ProjectController)
    root = real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}), name="raw")
    target = tmp_path / "cli.datacook"
    assert ctl.save_as(target)
    assert ctl.new()
    opened: list[object] = []
    ctl.open_data = lambda path=None: opened.append(path)  # ty: ignore[invalid-assignment]
    open_paths(window, [str(target), str(csv_file)])
    assert [n.id for n in real_app.session.nodes()] == [root]
    assert window.windowTitle() == "cli.datacook - DataCook"
    assert opened == [str(csv_file)]


class _SlowWriter:
    """Writes when it is told to (`go`), or fails."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.go = threading.Event()
        self.error: Exception | None = None
        monkeypatch.setattr(WriteCsv, "write", self.write)

    def write(self, _session: object, _node: str, path: pathlib.Path, _params: object) -> None:
        assert self.go.wait(20)
        if self.error is not None:
            raise self.error
        path.write_text("written")


@pytest.fixture
def exporting(
    real_app: AppController, ctl: ProjectController, tmp_path: pathlib.Path, monkeypatch
) -> Iterator[tuple[_SlowWriter, list[pathlib.Path], list[str]]]:
    """Three exports, two at a time: the last one waits."""
    writer = _SlowWriter(monkeypatch)
    messages: list[str] = []
    real_app.message_posted.connect(lambda m: messages.append(m.text))
    real_app.state.current = real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    real_app.commands.set_clean()
    paths = [tmp_path / f"out{i}.csv" for i in range(3)]
    for path in paths:
        assert ctl.export_data("csv", path, WriteCsv.Params())
    yield writer, paths, messages
    writer.go.set()


def _exports_dialog() -> QtWidgets.QProgressDialog:
    found = [w for w in QtWidgets.QApplication.topLevelWidgets() if w.isVisible()]
    [dialog] = [w for w in found if isinstance(w, QtWidgets.QProgressDialog)]
    return dialog


@pytest.mark.parametrize("leave", ["close", "new", "open"])
def test_exports_are_finished_before_the_project_goes(
    ctl: ProjectController, exporting, leave: str, tmp_path: pathlib.Path
) -> None:
    """The third one was never written, and the others were not reported."""
    writer, paths, messages = exporting
    project = tmp_path / "p.datacook"
    assert ctl.save_as(project)
    seen: list[str] = []

    def release() -> None:
        seen.append(_exports_dialog().labelText())
        writer.go.set()

    QtCore.QTimer.singleShot(100, release)
    assert {"close": ctl.close_requested, "new": ctl.new, "open": lambda: ctl.open(project)}[
        leave
    ]()
    assert seen == ["Still exporting: out0.csv, out1.csv, out2.csv"]
    assert [path.read_text() for path in paths] == ["written"] * 3
    assert {f"Exported {path.name}" for path in paths} <= set(messages)
    assert not ctl.running_exports()


def test_a_failed_export_keeps_the_project_open(ctl: ProjectController, exporting) -> None:
    writer, _paths, messages = exporting
    writer.error = OSError("disk full")
    writer.go.set()
    assert not ctl.close_requested()
    assert any("disk full" in text for text in messages)
    assert ctl.close_requested()  # nothing is left to wait for


def test_stopped_exports_can_be_started_again(
    real_app: AppController, ctl: ProjectController, exporting, qtbot
) -> None:
    writer, paths, messages = exporting

    def stop() -> None:
        button = _exports_dialog().findChild(QtWidgets.QPushButton)
        assert button is not None
        button.click()

    QtCore.QTimer.singleShot(100, stop)
    assert ctl.new()
    assert messages[-1] == "Stopped exporting out0.csv, out1.csv, out2.csv"
    real_app.state.current = real_app.commands.add_node(sources.InlineData.record(data={"a": [1]}))
    writer.go.set()
    qtbot.waitUntil(lambda: paths[0].exists() and paths[1].exists())
    assert not paths[2].exists()

    def again() -> bool:
        return ctl.export_data("csv", paths[0], WriteCsv.Params())

    qtbot.waitUntil(again)  # it was "already running" until the app was restarted
    qtbot.waitUntil(lambda: messages[-1] == "Exported out0.csv")
