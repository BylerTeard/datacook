"""Projects, recipes and settings: the old file stays until the new one is complete (#124)."""

import errno
import pathlib
from typing import TYPE_CHECKING, Any

import pytest

from datacook.app.settings import AppSettings
from datacook.engine import Session, project, recipes
from datacook.engine.ops import rows, sources


if TYPE_CHECKING:
    from collections.abc import Callable


def save_project(path: pathlib.Path, note: str) -> None:
    with Session() as session:
        session.add(sources.InlineData.record(data={"a": [1]}), comment=note)
        project.save(session, path)


def save_recipe(path: pathlib.Path, note: str) -> None:
    step = recipes.RecipeStep(rows.Head.record(n=1))
    recipes.Recipe("Clean", (step,), description=note).save(path)


def save_settings(path: pathlib.Path, note: str) -> None:
    AppSettings(agent_token=note).save(path)


def fill_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """From now on files take half of what is written to them, then the disk is full."""
    real_open = pathlib.Path.open

    def open_file(self: pathlib.Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        file = real_open(self, mode, *args, **kwargs)
        if "w" in mode:
            write = file.write

            def write_half(text: Any) -> None:
                write(text[: len(text) // 2])
                raise OSError(errno.ENOSPC, "No space left on device")

            file.write = write_half
        return file

    monkeypatch.setattr(pathlib.Path, "open", open_file)


@pytest.mark.parametrize("save", [save_project, save_recipe, save_settings])
def test_a_failed_save_keeps_the_old_file(
    save: Callable[[pathlib.Path, str], None],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "saved"
    save(path, "old")
    old = path.read_bytes()
    fill_disk(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        save(path, "new" * 1000)
    assert path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [path]  # no temporary files left


def test_file_names_that_are_not_valid_utf8(session: Session, tmp_path: pathlib.Path) -> None:
    """Linux: Python reads the byte 0xE9 of such a name as the lone surrogate U+DCE9."""
    name = "caf\udce9.csv"
    node = session.add(sources.ReadCsv.record(path=name), name="Café")
    path = tmp_path / "p.datacook"
    project.save(session, path)
    assert "Café" in path.read_text(encoding="utf-8")
    with Session() as loaded:
        project.load(loaded, path)
        assert loaded.nodes() == session.nodes()
    recipe = recipes.from_path(session, node.id, name="Import")
    recipe.save(tmp_path / "r.datacookrecipe")
    assert recipes.load(tmp_path / "r.datacookrecipe") == recipe
