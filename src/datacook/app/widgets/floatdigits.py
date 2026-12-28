"""How many digits the tables show of floats: all those a value has, not prettyqt's 6."""

import dataclasses
from typing import TYPE_CHECKING, Any, cast

from prettyqt.qt import QtCore


if TYPE_CHECKING:
    from prettyqt.dataframes.pandasmodels import DataFrameModel
    from prettyqt.dataframes.pandaswidgets import DataFrameViewer

DOUBLE = 15
"""Significant digits that every 64-bit float keeps (0.1 + 0.2 is still 0.3)."""
SINGLE = 7
"""The same for 32 bits: more would show digits of the conversion (0.1: 0.100000001490116)."""
_SINGLE_TYPES = frozenset({"float", "halffloat", "float16", "float32"})


def digits_for(df: Any) -> int:
    """The digits for a frame. A model has one format: 32-bit columns next to others get 15."""
    dtypes = {str(dtype).removesuffix("[pyarrow]").lower() for dtype in getattr(df, "dtypes", ())}
    floats = {name for name in dtypes if name in _SINGLE_TYPES or name in ("double", "float64")}
    return SINGLE if floats and floats <= _SINGLE_TYPES else DOUBLE


class _FloatDigits(QtCore.QObject):
    """Child of a model that sets its format when the frame changed."""

    def __init__(self, model: DataFrameModel) -> None:
        super().__init__(model)
        self._model = model
        model.holder.changed.connect(self.update)
        self.update()

    def update(self, _origin: object = None) -> None:
        options = self._model.get_format_options()
        digits = digits_for(self._model.holder.df)
        if options.float_precision != digits:
            self._model.set_format_options(dataclasses.replace(options, float_precision=digits))


def show_all_digits(model: DataFrameModel) -> None:
    """Show the floats of `model` with the digits they have, also after its frame changed."""
    _FloatDigits(model)


def viewer_model(viewer: DataFrameViewer) -> DataFrameModel:
    return cast("DataFrameModel", viewer.table_data.get_model(skip_proxies=True))
