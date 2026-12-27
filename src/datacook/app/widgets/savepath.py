"""Check the final file name after a save dialog."""

import pathlib
from typing import TYPE_CHECKING

from prettyqt.qt import QtWidgets

from datacook.i18n import _
lazy from datacook.engine.formats import COMPRESSION_EXTENSIONS


if TYPE_CHECKING:
    from collections.abc import Callable


def confirmed_save_path(
    chosen: str | None,
    extensions: tuple[str, ...],
    confirm_overwrite: Callable[[pathlib.Path], bool],
    *,
    compressed: bool = False,
) -> pathlib.Path | None:
    """Keep names checked by the dialog and confirm overwrites after adding an extension."""
    if not chosen:
        return None
    path = pathlib.Path(chosen)
    name = path.name
    if compressed and path.suffix.lower() in COMPRESSION_EXTENSIONS:
        name = path.stem
    if name.lower().endswith(extensions):
        return path

    target = path.with_name(path.name + extensions[0])
    if target.exists(follow_symlinks=False) and not confirm_overwrite(target):
        return None
    return target


def ask_overwrite(parent: QtWidgets.QWidget | None, path: pathlib.Path) -> bool:
    buttons = QtWidgets.QMessageBox.StandardButton
    answer = QtWidgets.QMessageBox.question(
        parent,
        "DataCook",
        str(_("{name} already exists. Do you want to replace it?")).format(name=path.name),
        buttons.Yes | buttons.No,
        buttons.No,
    )
    return answer == buttons.Yes
