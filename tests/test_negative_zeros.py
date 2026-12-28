"""-0.0: no table of a session has it, and the generated code gives the same tables."""

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from datacook.engine import EventKind, Session, codegen, frames, notebooks, project
from datacook.engine.ops import (
    OpError,
    code,
    columns,
    combine,
    groups,
    rows,
    sources,
    stats,
    values,
)


if TYPE_CHECKING:
    import pathlib

    from datacook.engine.node import Node
    from datacook.engine.ops import OpRecord


def _exec(script: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(script, namespace)
    return namespace


def _negative_zeros(frame: pd.DataFrame) -> int:
    floats = frame.select_dtypes("floating").astype("float64")
    return int((np.signbit(floats) & (floats == 0)).to_numpy().sum())


def _check(session: Session, node: Node, *, zeros: bool | None = None) -> pd.DataFrame:
    """The step's table; its script gives the same one and is read back as the same steps."""
    frame = session.materialize(node.id)
    assert not _negative_zeros(frame)
    if zeros is not None:
        assert session[node.id].record.zeros is zeros
    script = session.render_code([node.id])
    result = _exec(script.text)[script.variables[node.id]]
    pd.testing.assert_frame_equal(result, frame)
    assert not _negative_zeros(result)
    other = Session()
    steps = other.import_script(script.text)
    path = session.ancestors(node.id)
    assert [s.record for s in steps] == [n.record for n in path]
    assert [s.record.zeros for s in steps] == [n.record.zeros for n in path]
    assert other.code() == script.text
    return frame


@pytest.fixture
def csv(tmp_path: pathlib.Path) -> str:
    path = tmp_path / "zeros.csv"
    path.write_text("x,k,s\n-0.0,2,a\n0.0,1,b\n1.5,3,c\n,4,d\n")
    return str(path)


SUMS = combine.GroupByAggregate.record(by=["x"], aggregations=[{"column": "k"}])
BACKENDS = ["pyarrow", "numpy_nullable", None]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("record", "column", "expected"),
    [
        (rows.SortRows.record(by=["x", "k"]), "k", [1, 2, 3, 4]),
        (stats.ValueCounts.record(subset=["x"]), "count", [2, 1]),
        (
            combine.GroupByAggregate.record(by=["x"], aggregations=[{"column": "k"}]),
            "k_sum",
            [3, 3],
        ),
        (rows.FilterIsIn.record(column="x", values=[0.0]), "k", [2, 1]),
        (rows.FilterIsIn.record(column="x", values=[-0.0]), "k", [2, 1]),
    ],
)
def test_steps_that_use_floats_as_keys(
    csv: str, backend: Any, record: OpRecord, column: str, expected: list[int]
):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv, dtype_backend=backend))
    frame = _check(session, session.add(record, [table]), zeros=False)
    assert frame[column].tolist() == expected
    assert session[table.id].record.zeros


def test_steps_that_use_floats_as_keys_of_typed_in_data():
    record = sources.InlineData.record(data={"x": [-0.0, 0.0, 1.5], "k": [2, 1, 3]})
    session = Session()
    table = session.add(record)
    _check(session, table, zeros=False)  # 0.0 in the params
    frame = _check(session, session.add(rows.SortRows.record(by=["x", "k"]), [table]))
    assert frame["k"].tolist() == [1, 2, 3]


FLOATS = pd.DataFrame({
    "x": pd.Series([-0.0, 0.0, 1.5], dtype="double[pyarrow]"),
    "s": pd.Series(["a", "b", "c"], dtype="string[pyarrow]"),
})


@pytest.mark.parametrize(
    ("op", "suffix", "write"),
    [
        (sources.ReadParquet, "parquet", lambda path: FLOATS.to_parquet(path)),
        (sources.ReadFeather, "feather", lambda path: FLOATS.to_feather(path)),
        (sources.ReadJson, "json", lambda path: path.write_text('[{"x": -0.0}, {"x": 1.5}]')),
    ],
)
def test_readers(tmp_path: pathlib.Path, op: Any, suffix: str, write: Any):
    path = tmp_path / f"data.{suffix}"
    write(path)
    session = Session()
    _check(session, session.add(op.record(path=str(path))), zeros=True)


def test_ordinary_files_and_steps_have_no_extra_code(tmp_path: pathlib.Path):
    path = tmp_path / "plain.csv"
    path.write_text("x,k\n0.0,2\n-1.5,1\n,3\n")
    session = Session()
    table = session.add(sources.ReadCsv.record(path=str(path)))
    _check(session, session.add(columns.CalculateColumns.record(expr="y = x * k"), [table]))
    assert "-0.0" not in session.code()


def test_calculated_columns(csv: str):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    # integers stay integers next to the float column
    formula = columns.CalculateColumns.record(expr="y = x * -1\nn = k * -1")
    step = session.add(formula, [table])
    frame = _check(session, step, zeros=True)
    assert [str(t) for t in frame.dtypes[["y", "n"]]] == ["double[pyarrow]", "int64[pyarrow]"]
    sort = session.add(rows.SortRows.record(by=["y", "k"]), [step])
    assert _check(session, sort)["k"].tolist() == [3, 1, 2, 4]


@pytest.mark.parametrize(
    "record",
    [
        columns.ChangeDtypes.record(dtype={"t": "double[pyarrow]"}),
        groups.GroupTransform.record(by=["g"], columns=["v"], func="share"),
    ],
)
def test_other_steps(record: OpRecord):
    data = {"t": ["-0.0", "1", "2"], "g": ["a", "a", "b"], "v": [0.0, -1.0, 2.0]}
    session = Session()
    table = session.add(sources.InlineData.record(data=data))
    _check(session, session.add(record, [table]), zeros=True)


@pytest.mark.parametrize("branch", [False, True])
def test_custom_code(csv: str, branch: bool):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    step = session.add(code.CustomCode.record(code='df["y"] = -df["x"]'), [table])
    if branch:
        session.add(rows.Head.record(n=1), [table])
    sort = session.add(rows.SortRows.record(by=["y", "k"]), [step])
    assert _check(session, sort, zeros=False)["k"].tolist() == [3, 1, 2, 4]
    assert session[step.id].record.zeros


def test_custom_code_with_another_result(csv: str):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    record = code.CustomCode.record(code='other = df[["x"]] * -1\ndf = other')
    _check(session, session.add(record, [table]), zeros=True)


def test_project_file_keeps_the_mark(csv: str):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    session.materialize(table.id)
    other = Session()
    project.from_dict(other, json.loads(project.dumps(session)))
    assert other.code() == session.code()
    old = project.to_dict(session)
    del old["nodes"][0]["zeros"]  # of an older version: marked when it is computed
    third = Session()
    project.from_dict(third, old)
    third.materialize(table.id)
    assert third.code() == session.code()


@pytest.mark.parametrize(
    ("render", "suffix"), [(notebooks.to_marimo, ".py"), (notebooks.to_ipynb, ".ipynb")]
)
def test_notebooks(csv: str, render: Any, suffix: str):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    sort = session.add(rows.SortRows.record(by=["x", "k"]), [table])
    session.materialize(sort.id)
    nodes = {n.id: n for n in session.nodes()}
    text = render(notebooks.cells(nodes, session.registry))
    steps = notebooks.parse(text, session.registry, suffix)
    assert [s.record.zeros for s in steps] == [True, False]
    assert [s.record for s in steps] == [n.record for n in session.nodes()]


def test_the_mark_is_no_edit(csv: str):
    """Same generation, one CHANGED event before the table."""
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    events = []
    session.subscribe(lambda e: events.append((e.kind, e.generation)))
    session.materialize(table.id)
    session.drop(table.id)
    session.materialize(table.id)
    done = (EventKind.MATERIALIZED, table.generation)
    assert events == [
        (EventKind.CHANGED, table.generation),
        done,
        (EventKind.EVICTED, None),
        done,
    ]
    assert session[table.id].record == table.record
    assert session.update(table.id, table.record).record.zeros


def test_the_mark_follows_the_data(csv: str, tmp_path: pathlib.Path):
    plain = tmp_path / "plain.csv"
    plain.write_text("x\n1.5\n")
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    step = session.add(columns.CalculateColumns.record(expr="y = -x"), [table])
    session.materialize(step.id)
    assert session.code().count("-0.0") == 2
    session.update(table.id, sources.ReadCsv.record(path=str(plain)))
    session.materialize(step.id)
    assert "-0.0" not in session.code()


def test_columns_with_the_same_name():
    """Of two columns "a", only the float one is changed (`replace` refuses decimals)."""
    session = Session()
    table = session.add(sources.InlineData.record(data={"x": [0.0, 1.5]}))
    record = code.CustomCode.record(
        code="import pyarrow as pa\n"
        "d = df['x'].astype(pd.ArrowDtype(pa.decimal128(30, 2)))\n"
        "df = pd.concat([-df, d, d == 0], axis=1).set_axis(['a', 'a', 'o'], axis=1)\n"
        "df['o'] = df['o'].astype(object)"
    )
    frame = _check(session, session.add(record, [table]), zeros=True)
    assert frame["o"].tolist() == [True, False]


def test_custom_code_with_the_name_of_a_builtin(csv: str):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    record = code.CustomCode.record(code='dict = 1\ndf["y"] = -df["x"] * dict')
    _check(session, session.add(record, [table]), zeros=True)


def test_params_have_no_negative_zeros():
    params = values.Clip.Params.model_validate({"columns": ["x"], "lower": "-0.0"})
    assert repr(params.lower) == "0.0"
    data = sources.InlineData.Params(data={"x": [-0.0, None, -1.5]}).data
    assert repr(data) == "{'x': [0.0, None, -1.5]}"


def test_an_index_with_both_zeros_is_named_in_the_error(csv: str):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv, index_col="x"))
    sort = rows.SortRows.record(by=["x", "k"])
    with pytest.raises(OpError, match=r"row index has both 0\.0 and -0\.0"):
        session.materialize(session.add(sort, [table]).id)
    column = session.add(rows.ResetIndex.record(), [table])
    assert _check(session, session.add(sort, [column]))["k"].tolist() == [1, 2, 3, 4]


def test_committed_preview_is_marked(csv: str):
    session = Session()
    table = session.add(sources.ReadCsv.record(path=csv))
    record = columns.CalculateColumns.record(expr="y = -x")
    assert not _negative_zeros(session.evaluate(record, [table], head=2))
    assert not _negative_zeros(session.evaluate(record, [table]))
    _check(session, session.add(record, [table]), zeros=True)


def test_preview_head_has_no_negative_zeros(csv: str):
    record = sources.ReadCsv.record(path=csv)
    assert not _negative_zeros(Session().evaluate(record, head=2))


def _arrow(values: list[Any], kind: Any) -> pd.Series:
    return pd.Series(pd.arrays.ArrowExtensionArray(pa.array(values, kind)))


@pytest.mark.parametrize(
    "column",
    [
        _arrow([1.0, -0.0, None, float("nan"), 0.0], pa.float64()),
        _arrow([1.0, -0.0, None, float("nan"), 0.0], pa.float32()),
        _arrow([1.0, -0.0, None, 0.0], pa.float16()),
        _arrow([1.0, -0.0, None, 0.0], pa.float64())[1:],  # an offset in the buffer
        pd.Series([1.0, -0.0, None, 0.0], dtype="Float64"),
        pd.Series([1.0, -0.0, None, 0.0], dtype="Float32"),
        pd.Series([1.0, -0.0, float("nan"), 0.0]),
        pd.Series([1.0, -0.0, float("nan"), 0.0], dtype="float32"),
        pd.Series([1.0, -0.0, 0.0], dtype=">f8"),
    ],
    ids=lambda c: f"{c.dtype}-{len(c)}",
)
def test_only_the_sign_of_zeros_changes(column: pd.Series):
    other = pd.Series([False, -0.0, 0, "a", None], dtype=object)
    frame = pd.DataFrame({"a": column, "o": other.head(len(column)).set_axis(column.index)})
    frame.insert(2, "a", frame["a"], allow_duplicates=True)
    result = frames.without_negative_zeros(frame)
    assert result is not None
    pd.testing.assert_frame_equal(result, frame)  # 0.0 == -0.0; types, NaN and NA are kept
    for i in (0, 2):
        old, new = frame.iloc[:, i], result.iloc[:, i]
        assert not _negative_zeros(new.to_frame())
        assert [v is pd.NA for v in new] == [v is pd.NA for v in old]
    assert _negative_zeros(frame) == 2  # the input is as it was
    assert result["o"].tolist() is not None
    assert [repr(v) for v in result["o"]] == [repr(v) for v in frame["o"]]
    script = {"df": frame}
    exec(codegen.ZEROS_CODE.format("df"), script)
    pd.testing.assert_frame_equal(script["df"], result)
    assert not _negative_zeros(script["df"])


def test_nothing_to_do():
    masked = pd.arrays.FloatingArray(np.array([-0.0, 1.0]), np.array([True, False]))
    values = pa.array(np.array([-0.0, 1.0]), mask=np.array([True, False]))
    tables = [
        pd.DataFrame(),
        pd.DataFrame({"i": [0, -1], "s": ["-0.0", "b"], "f": [0.0, -1.0]}),
        pd.DataFrame({
            "f": pd.Series([], dtype="double[pyarrow]"),
            "g": pd.Series([], dtype=float),
        }),
        pd.DataFrame({"m": masked, "a": pd.arrays.ArrowExtensionArray(values)}),  # below NA
        pd.DataFrame({"n": pd.Series([None, None], dtype="double[pyarrow]")}),
    ]
    assert [frames.without_negative_zeros(table) for table in tables] == [None] * len(tables)


def test_unchanged_columns_stay_shared():
    big = pd.Series(np.arange(1000.0), dtype="double[pyarrow]")
    frame = pd.DataFrame({"big": big, "n": np.arange(1000.0), "x": big * -1})
    result = frames.without_negative_zeros(frame)
    assert result is not None
    shared = frames.buffers(frame).keys() & frames.buffers(result[["big", "n"]]).keys()
    assert len(shared) == 2
    # columns of the inputs are not looked at again
    assert frames.without_negative_zeros(frame, [frame]) is None
