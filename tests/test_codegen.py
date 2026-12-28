"""Whole-tree / path scripts and parsing them back."""

import ast
from typing import TYPE_CHECKING
lazy import pathlib

import pandas as pd
import pytest

from datacook.engine import Session, codegen, parser
from datacook.engine.node import Node
from datacook.engine.ops import base, code, columns, combine, missing, rows, sources
from datacook.i18n import _


if TYPE_CHECKING:
    from datacook.engine.ops import OpRecord


@pytest.mark.parametrize(
    "call",
    [
        'read_csv("m.csv")',
        'read_excel("m.xlsx")',
        'read_parquet("m.parquet")',
        'read_feather("m.feather")',
        'read_json("m.json")',
        "read_clipboard()",
    ],
)
def test_import_reader_keeps_pandas_default(session: Session, call: str) -> None:
    [node] = session.import_script(f"import pandas as pd\n\ndf = pd.{call}")
    assert node.record.op_id == call.partition("(")[0]
    assert "dtype_backend" not in session.code()


def test_import_csv_preserves_missing_values_in_filter(
    session: Session, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "m.csv"
    path.write_text("name,status\nann,open\nbob,\ncid,closed\n", encoding="utf-8")
    script = (
        f"import pandas as pd\n\ndf = pd.read_csv({str(path)!r})\n\n"
        'df = df[df["status"] != "closed"]'
    )
    nodes = session.import_script(script)
    assert [n.record.op_id for n in nodes] == ["read_csv", "filter_compare"]
    result = session.materialize(nodes[-1].id)
    assert result["name"].tolist() == ["ann", "bob"]
    assert "dtype_backend" not in session.code()
    assert sources.ReadCsv.Params(path=str(path)).dtype_backend == "pyarrow"


def test_import_convert_dtypes_keeps_pandas_default(
    session: Session, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / "x.csv"
    path.write_text("a,b\n1,2\n3,\n", encoding="utf-8")
    script = f"import pandas as pd\n\ndf = pd.read_csv({str(path)!r})\n\ndf = df.convert_dtypes()"
    nodes = session.import_script(script)
    assert [n.record.op_id for n in nodes] == ["read_csv", "convert_dtypes"]
    pd.testing.assert_frame_equal(
        session.materialize(nodes[-1].id), pd.read_csv(path).convert_dtypes()
    )
    assert "dtype_backend" not in session.code()
    assert columns.ConvertDtypes.Params().dtype_backend == "pyarrow"


@pytest.fixture
def tree(session: Session):
    src = session.add(
        sources.InlineData.record(data={"k": [1, 2, 3, 1], "x": [1.5, None, 3.0, 4.0]}),
        name="raw",
    )
    sort = session.add(rows.SortRows.record(by=["x"], ascending=False), [src])
    fill = session.add(missing.FillForward.record(), [sort])
    ren = session.add(columns.RenameColumns.record(columns={"x": "y"}), [src], name="Renamed")
    merged = session.add(combine.Merge.record(how="left", on=["k"]), [fill, ren])
    custom = session.add(code.CustomCode.record(code='df["z"] = df["k"] * 2'), [merged])
    agg = session.add(
        combine.GroupByAggregate.record(by=["k"], aggregations=[{"column": "z", "func": "sum"}]),
        [custom],
    )
    return {n: session[node.id] for n, node in locals().items() if hasattr(node, "record")}


TREE_SCRIPT = """\
import numpy as np
import pandas as pd

# raw
df_raw = pd.DataFrame({"k": [1, 2, 3, 1], "x": [1.5, None, 3.0, 4.0]}).convert_dtypes(dtype_backend="pyarrow")

# Sort rows
df = df_raw.sort_values(by=["x"], ascending=False)

# Fill forward
df = df.ffill()

# Renamed
df_renamed = df_raw.rename(columns={"x": "y"})

# Merge
df = df.merge(df_renamed, how="left", on=["k"])

# Custom code
df["z"] = df["k"] * 2

# Group and aggregate
df = df.groupby(["k"], as_index=False).agg(z_sum=("z", "sum"))
"""  # noqa: E501


def test_tree_script_golden(session: Session, tree) -> None:
    assert session.code() == TREE_SCRIPT


def test_script_spans(session: Session, tree) -> None:
    multi = session.add(
        code.CustomCode.record(code='df["a"] = 1\ndf["b"] = 2'), [tree["agg"]], name="two lines"
    )
    script = session.render_code()
    lines = script.text.splitlines()
    assert script.text == session.code()
    assert list(script.spans) == [n.id for n in session.nodes()]
    assert script.spans[tree["src"].id] == (4, 5)
    assert script.spans[tree["sort"].id] == (7, 8)
    assert script.spans[multi.id] == (len(lines) - 2, len(lines))
    for node in session.nodes():
        first, last = script.spans[node.id]
        assert lines[first - 1].startswith("# ")
        assert lines[last - 1]
        assert last == len(lines) or not lines[last]  # a blank line follows each block
    # a subset keeps spans consistent with its own text
    sub = session.render_code([tree["ren"].id])
    assert sub.spans == {tree["src"].id: (3, 4), tree["ren"].id: (6, 7)}
    assert (
        codegen.script_spans({n.id: n for n in session.nodes()}, session.registry, [tree["ren"].id])
        == sub.spans
    )


def test_script_spans_without_imports() -> None:
    class Constant(base.Op):
        id = "test_constant"
        title = _("Constant")
        n_inputs = 0
        imports = ()

        @classmethod
        def to_code(cls, params, inputs, output) -> str:
            return f"{output} = 1"

    node = Node("n1", Constant.record())
    registry = {Constant.id: Constant}
    script = codegen.render({node.id: node}, registry)  # ty: ignore[invalid-argument-type]
    assert script.text == "# Constant\ndf = 1\n"
    assert script.spans == {"n1": (1, 2)}


def test_script_reproduces_every_node(session: Session, tree) -> None:
    for node in session.nodes():
        namespace: dict = {}
        exec(session.code([node.id]), namespace)
        last = parser.parse(session.code([node.id]), session.registry).steps[-1].output
        pd.testing.assert_frame_equal(namespace[last], session.materialize(node.id))


def test_branches_get_own_variables(session: Session, tree) -> None:
    head = session.add(rows.Head.record(n=2), [tree["sort"]])
    text = session.code()
    # the sort result feeds two steps now: both branches get their own variable
    assert "df = df_raw.sort_values" in text
    assert "df2 = df.ffill()" in text
    assert "df3 = df.head(2)" in text
    namespace: dict = {}
    exec(text, namespace)
    out = parser.parse(text, session.registry)
    for step, node in zip(out.steps, session.nodes(), strict=True):
        assert step.record == node.record
    pd.testing.assert_frame_equal(namespace["df2"], session.materialize(tree["agg"].id))
    pd.testing.assert_frame_equal(namespace["df3"], session.materialize(head.id))


def test_parse_rebuilds_tree(session: Session, tree) -> None:
    text = session.code()
    with Session() as other:
        created = other.import_script(text)
        assert [n.record for n in created] == [n.record for n in session.nodes()]
        index = {n.id: i for i, n in enumerate(session.nodes())}
        assert [tuple(created.index(other[p]) for p in n.parents) for n in created] == [
            tuple(index[p] for p in n.parents) for n in session.nodes()
        ]
        assert [n.name for n in created] == [n.name for n in session.nodes()]
        assert other.code() == text


def test_unknown_statements_become_custom_code(session: Session) -> None:
    text = (
        "import pandas as pd\n\n"
        'df = pd.DataFrame({"a": [3, 1, 2]}).convert_dtypes(dtype_backend="pyarrow")\n'
        'df = df.sort_values(by=["a"])\n\n'
        "# my step\n"
        'df["b"] = df["a"] + 1\n'
        "df = df.head(2)  # mixed block: one custom step\n\n"
        "df = df.head(1)\n"
    )
    parsed = parser.parse(text, session.registry)
    assert [s.record.op_id for s in parsed.steps] == [
        "inline_data",
        "sort_rows",
        "custom_code",
        "head",
    ]
    assert parsed.steps[2].name == "my step"
    assert parsed.steps[2].record.params.code == (  # ty: ignore[unresolved-attribute]
        'df["b"] = df["a"] + 1\ndf = df.head(2)  # mixed block: one custom step'
    )
    nodes = session.import_script(text)
    assert session.materialize(nodes[-1].id).to_dict("list") == {"a": [1], "b": [2]}


def test_parse_errors_have_line_numbers(session: Session) -> None:
    with pytest.raises(parser.ParseError) as info:
        parser.parse("import pandas as pd\n\ndf = df.sort_values(by=\n", session.registry)
    assert info.value.lineno == 3
    with pytest.raises(parser.ParseError, match="line 2: sort_rows") as info:
        parser.parse(
            '\ndf = df.sort_values(by="x", na_position="middle")', session.registry, ["df"]
        )
    assert info.value.lineno == 2
    with pytest.raises(parser.ParseError, match=r"line 1:.*no 'df'"):
        parser.parse("print('hi')\n", session.registry)


def test_non_literal_arguments_are_custom_code(session: Session) -> None:
    parsed = parser.parse("df = df.head(n)\n", session.registry, ["df"])
    assert parsed.steps[0].record.op_id == "custom_code"


CUSTOM_CASES = {
    # in-place edits on a branch must not reach the parent frame or its other children (#5)
    "in_place": 'df["a"] = 999\ndf["extra"] = 1',
    # a blank line must not split the step (#11)
    "blank_line": 'k = 10\n\ndf = df.assign(b=df["a"] * k)',
    "decorator": '@np.vectorize\ndef twice(x):\n    return x * 2\n\ndf["b"] = twice(df["a"])',
    "decorator_first": '@np.vectorize\ndef twice(x):\n    return x * 2\ndf["b"] = twice(df["a"])',
    "comments": '# leading comment\ndf["b"] = 1\n# trailing comment',
    "comment_only": "# only a comment",
    # indenting a triple-quoted string for the function form would change its value (#55)
    # code for a module, not for a function (#131)
    "star_import": 'from math import *\ndf["c"] = floor(2.5)',
    "future": 'from __future__ import annotations\ndf["c"] = """\\n"""',
    "global": (
        "total = 0\ndef add(v):\n    global total\n    total += v\n"
        "    return total\ndf['c'] = df['a'].map(add)"
    ),
    "star_return": 'from math import *\ndf["c"] = """a\nreturn b"""',
    "star_quotes": "from math import *\ndf['c'] = '''a\n b''' + \"\"\"\\t\"\"\"",
    "triple_quoted": 'df["s"] = """x\ny\n  z"""\ndf["t"] = f"""{len(df)}\n{df["a"].sum()}\n"""',
}


@pytest.mark.parametrize("branch", [False, True], ids=["linear", "branch"])
@pytest.mark.parametrize("name", [None, "my step"], ids=["unnamed", "named"])
@pytest.mark.parametrize("custom", list(CUSTOM_CASES.values()), ids=list(CUSTOM_CASES))
def test_custom_code_roundtrip(session: Session, custom: str, name: str | None, branch: bool):
    src = session.add(sources.InlineData.record(data={"a": [1, 2, 3]}))
    session.add(code.CustomCode.record(code=custom), [src], name=name)
    if branch:
        session.add(rows.Head.record(n=2), [src])
    script = session.render_code()
    namespace: dict = {}
    exec(script.text, namespace)
    last = {var: node_id for node_id, var in script.variables.items()}  # not rebound later
    for node_id, var in script.variables.items():
        if last[var] == node_id:
            pd.testing.assert_frame_equal(namespace[var], session.materialize(node_id))
    with Session() as other:
        created = other.import_script(script.text)
        assert [(n.record, n.name) for n in created] == [
            (n.record, n.name) for n in session.nodes()
        ]
        assert other.code() == script.text


def test_label_line_breaks(session: Session) -> None:
    src = session.add(sources.InlineData.record(data={"a": [1]}), name="sales\r\n2026")
    head = session.add(rows.Head.record(n=1), [src], name="a\rb\u2028c")
    script = session.render_code()
    ast.parse(script.text)
    lines = script.text.split("\n")
    assert lines[script.spans[src.id][0] - 1] == "# sales 2026"
    assert lines[script.spans[head.id][0] - 1] == "# a b c"
    assert script.spans[head.id][1] == len(lines) - 1
    with Session() as other:
        created = other.import_script(script.text)
        assert [n.name for n in created] == ["sales 2026", "a b c"]


@pytest.mark.parametrize(
    "text",
    [
        'df = df.sort_values("a")',
        'df = df.sort_values(["a"])',
        'df = df.drop("a", axis=1)',
        'df = df.drop(["a"], axis="columns")',
    ],
)
def test_calls_an_op_cannot_express_are_custom_code(session: Session, text: str) -> None:
    """Valid pandas calls with the method of an op but arguments it lacks: custom code (#10)."""
    parsed = parser.parse(text, session.registry, ["df"])
    assert parsed.records == [code.CustomCode.record(code=text)]


@pytest.mark.parametrize(
    ("text", "record"),
    [
        ('df = df.sort_values(by="a")', rows.SortRows.record(by=["a"])),
        ('df = df.drop(columns="a")', columns.DropColumns.record(columns=["a"])),
        ('df = df.dropna(subset="a")', missing.DropMissing.record(subset=["a"])),
    ],
)
def test_single_column_name_for_a_column_list(session: Session, text: str, record) -> None:
    """One column name where an op takes a list: pandas does the same with both (#10)."""
    parsed = parser.parse(text, session.registry, ["df"])
    assert parsed.records == [record]
    op = session.registry.get(record.op_id)
    again = parser.parse(op.to_code(record.params, ["df"], "df"), session.registry, ["df"])
    assert again.records == [record]


def test_invalid_value_of_a_recognised_call_is_an_error(session: Session) -> None:
    """The op's call with a value its params reject is still reported, not custom code."""
    with pytest.raises(parser.ParseError, match="line 1: sort_rows"):
        parser.parse('df = df.sort_values(by=["a"], kind="bogus")', session.registry, ["df"])


# --- regression tests (#122, #123, #127, #132, #136) -------------------------------------


def test_custom_code_helper_colliding_with_script_var_or_import_uses_function(
    session: Session,
) -> None:
    """#122: custom code binding a script variable (e.g. df2) or import (pd) stays isolated."""
    a = session.add(sources.InlineData.record(data={"amount": [50, None, 60]}))
    b = session.add(sources.InlineData.record(data={"amount": [400, 440]}))
    step = session.add(
        code.CustomCode.record(code='df2 = df.dropna()\ndf = df2[df2["amount"] > 10]'),
        [a.id],
    )
    both = session.add(combine.Concat.record(), [step.id, b.id])
    script = session.code()
    assert "def custom_step(df):" in script
    ns: dict = {}
    exec(script, ns)
    assert ns["df"]["amount"].sum() == session.materialize(both.id)["amount"].sum() == 950
    with Session() as other:
        nodes = other.import_script(script)
        assert other.materialize(nodes[-1].id)["amount"].sum() == 950

    # Also protect imported module aliases like pd / np
    with Session() as s2:
        src = s2.add(sources.InlineData.record(data={"a": [1, 2]}))
        c = s2.add(code.CustomCode.record(code='pd = 42\ndf["x"] = pd'), [src.id])
        s2.add(rows.Head.record(n=1), [c.id])
        out = s2.code()
        assert "def custom_step(df):" in out
        ns2: dict = {}
        exec(out, ns2)
        assert ns2["df"]["x"].tolist() == [42]


def test_import_custom_code_on_non_df_variables_and_rejects_multi_table(
    session: Session, tmp_path
) -> None:
    """#123: custom blocks reading/assigning non-df variables follow the real table flow."""
    csv_path = tmp_path / "sales.csv"
    pd.DataFrame({"item": list("abcd"), "price": [5, 20, 30, 40], "qty": [1, 2, 3, 4]}).to_csv(
        csv_path, index=False
    )
    read = f"import pandas as pd\n\ndf = pd.read_csv({str(csv_path)!r})\n\n"

    # Case 1: result assigned to a new variable
    script1 = read + 'result = df[df["price"] * df["qty"] > 50]\n'
    ns1: dict = {}
    exec(script1, ns1)
    with Session() as s1:
        nodes1 = s1.import_script(script1)
        assert s1.materialize(nodes1[-1].id).to_dict("list") == ns1["result"].to_dict("list")

    # Case 2: in-place mutation of another table variable
    script2 = (
        read
        + "clean = df.dropna()\n\n"
        + 'clean["price"] = clean["price"] * 2\n\n'
        + 'result = clean.sort_values(by=["price"])\n'
    )
    ns2: dict = {}
    exec(script2, ns2)
    with Session() as s2:
        nodes2 = s2.import_script(script2)
        assert s2.materialize(nodes2[-1].id).to_dict("list") == ns2["result"].to_dict("list")

    # Case 3: non-DataFrame assignment keeps df intact
    script3 = read + 'total = df["price"].sum()\n\ndf = df.head(2)\n'
    with Session() as s3:
        nodes3 = s3.import_script(script3)
        assert s3.materialize(nodes3[-1].id)["price"].tolist() == [5, 20]

    # Case 4: custom block reading two tables raises ParseError instead of silently dropping one
    script4 = (
        read
        + f"other = pd.read_csv({str(csv_path)!r})\n\n"
        + 'both = df[df["price"] > other["price"].mean()]\n'
    )
    with pytest.raises(parser.ParseError, match="multiple tables"):
        parser.parse(script4, session.registry)


def test_import_preserves_lines_after_unicode_line_separator_and_form_feed(
    session: Session,
) -> None:
    """#127: U+2028 / form feed in comments or strings must not desync AST line numbers."""
    a = session.add(sources.InlineData.record(data={"b": ["x", "y"]}))
    c = session.add(
        code.CustomCode.record(code='df["b"] = df["b"].str.upper()  # note\u2028continued\fok'),
        [a.id],
    )
    d = session.add(code.CustomCode.record(code='df["d"] = 1\ndf["e"] = 2'), [c.id])
    script = session.code()
    with Session() as other:
        nodes = other.import_script(script)
        assert list(other.materialize(nodes[-1].id).columns) == list(
            session.materialize(d.id).columns
        )
        assert nodes[-1].record.params.code == 'df["d"] = 1\ndf["e"] = 2'  # ty: ignore[unresolved-attribute]


def test_nfkc_equivalent_step_names_get_distinct_variables(session: Session) -> None:
    """#132: look-alike Unicode names (U+00B5 vs U+03BC) must not collide as Python identifiers."""
    a = session.add(sources.InlineData.record(data={"w": [10, 20]}), name="Weight \u00b5g")
    b = session.add(sources.InlineData.record(data={"w": [7, 8]}), name="Weight \u03bcg")
    both = session.add(combine.Concat.record(), [a.id, b.id])
    rendered = session.render_code()
    assert rendered.variables[a.id] != rendered.variables[b.id]
    ns: dict = {}
    exec(rendered.text, ns)
    out_var = rendered.variables[both.id]
    assert ns[out_var]["w"].tolist() == session.materialize(both.id)["w"].tolist() == [10, 20, 7, 8]


def test_german_exported_script_keeps_unnamed_steps_unnamed_in_english() -> None:
    """#136: op titles in any shipped language are recognised as default titles, not step names."""
    from datacook import i18n

    try:
        i18n.set_language("de")
        with Session() as s:
            a = s.add(sources.InlineData.record(data={"a": [1, 2]}))
            s.add(rows.Head.record(n=1), [a.id])
            script = s.code()

        for lang in ("de", "en"):
            i18n.set_language(lang)
            with Session() as s:
                nodes = s.import_script(script)
                assert [n.name for n in nodes] == [None, None]
    finally:
        i18n.set_language(None)


@pytest.mark.parametrize(
    "text",
    [
        'total = df["a"].sum()',
        "n = 2\nfor i in range(n):\n    df = df.iloc[1:]",
        "k = 1\nif k:\n    df = df.iloc[2:]",
        "k = 1\ndf, m = df.iloc[2:], 3",
        "x = (df := df.iloc[2:])",
        "def f(d):\n    d['z'] = 1\nn = f(df)",
        "d = df\nd['z'] = 1",
        "df['z'] = 1\nn = len(df)",
    ],
)
def test_exported_custom_code_comes_back_as_the_same_step(session: Session, text: str) -> None:
    """Also if it assigns other names, or changes `df` where the parser does not see it."""
    source = session.add(sources.InlineData.record(data={"a": [1, 2, 3, 4]}))
    step = session.add(code.CustomCode.record(code=text), [source.id])
    last = session.add(rows.Head.record(n=1), [step.id])
    script = session.code()
    ns: dict = {}
    exec(script, ns)
    expected = session.materialize(last.id).to_dict("list")
    assert ns["df"].to_dict("list") == expected
    with Session() as other:
        nodes = other.import_script(script)
        assert [n.record for n in nodes] == [n.record for n in session.nodes()]
        assert [n.parents for n in nodes] == [(), (nodes[0].id,), (nodes[1].id,)]
        assert other.materialize(nodes[-1].id).to_dict("list") == expected


READ = """\
import pandas as pd

df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}).convert_dtypes(dtype_backend="pyarrow")

"""


@pytest.mark.parametrize(
    "text",
    [
        "n = 2\nfor i in range(n):\n    df = df.iloc[1:]\n\nresult = df.head(1)",
        "k = 1\nif k:\n    df = df[df['a'] > 1]\n\nresult = df.head(1)",
        # one block that changes a table and makes another
        "df['c'] = df['a'] * df['b']\nresult = df[df['c'] * 2 > 20]",
        "df['c'] = df['a'] * df['b']\nresult = df[df['c'] * 2 > 20]\nprint(len(result))",
        "df['c'] = 1\nmask = df['a'] > 1\nresult = df[mask]",
        "new = df[df['a'] * 2 > 2]\nold = df[df['a'] * 2 < 4]\n\nresult = new.head(1)",
        "new = df[['a', 'b']]\n\nnew += 1\n\nresult = new.head(2)",
        "new = df\nnew['c'] = 1\n\nresult = df.head(2)",
    ],
)
def test_import_follows_every_table_of_a_block(session: Session, text: str) -> None:
    ns: dict = {}
    exec(READ + text, ns)
    nodes = session.import_script(READ + text)
    assert session.materialize(nodes[-1].id).to_dict("list") == ns["result"].to_dict("list")


def test_import_does_not_take_a_value_for_the_whole_table(session: Session) -> None:
    nodes = session.import_script(READ + "a = df['a'] * 2\n\nresult = a.head(1)")
    with pytest.raises(base.OpError, match="must leave a DataFrame"):
        session.materialize(nodes[-1].id)


def test_custom_code_with_the_imports_of_the_script_stays_as_it_is(session: Session) -> None:
    a = session.add(sources.InlineData.record(data={"a": [1, 2]}))
    text = "import numpy as np\ndf['b'] = np.sqrt(df['a'])"
    session.add(code.CustomCode.record(code=text), [a.id])
    assert session.code().endswith(f"# Custom code\n{text}\n")


def _import_like_python(text: str) -> list[OpRecord]:
    """The records of an imported script, after checking that its steps give `df` as Python."""
    ns: dict = {}
    exec(text, ns)
    with Session() as s:
        nodes = s.import_script(text)
        pd.testing.assert_frame_equal(s.materialize(nodes[-1].id), ns["df"])
        exported: dict = {}
        exec(s.code(), exported)
        pd.testing.assert_frame_equal(exported["df"], ns["df"])
        with Session() as other:
            again = other.import_script(s.code())
            assert [n.record for n in again] == [n.record for n in nodes]
        return [n.record for n in nodes]


@pytest.mark.parametrize(
    ("definitions", "text", "code_"),
    [
        (
            "import re",
            'df["b"] = df["a"].map(lambda v: re.sub("1", "x", str(v)))',
            'import re\ndf["b"] = df["a"].map(lambda v: re.sub("1", "x", str(v)))',
        ),
        (
            "import xml.dom\nimport re\n\nimport re\nimport xml.sax\nimport xml.dom",
            'df["b"] = [len(m.__name__) for m in (re, xml.dom, re)]',
            (
                "import xml.dom\nimport re\nimport xml.sax\n"
                'df["b"] = [len(m.__name__) for m in (re, xml.dom, re)]'
            ),
        ),
        ("rate = 1.19", 'df["b"] = df["a"] * rate', 'rate = 1.19\ndf["b"] = df["a"] * rate'),
        (
            "import os, math\nfrom datetime import date, timedelta, datetime",
            'df["b"] = math.pi\ndf["c"] = date(2026, 1, 1) + timedelta(1)',
            (
                "import math\nfrom datetime import date, timedelta\n"
                'df["b"] = math.pi\ndf["c"] = date(2026, 1, 1) + timedelta(1)'
            ),
        ),
        # what the definitions need in turn, in the script's order, with their comments
        (
            (
                "FACTOR = 3\nUNUSED = 1\n\n"
                "# doubles\ndef double(v):\n    return v * FACTOR * two()\n\n\n"
                "def two():\n    return 2"
            ),
            'df["b"] = double(df["a"])',
            (
                "FACTOR = 3\n# doubles\ndef double(v):\n    return v * FACTOR * two()\n"
                'def two():\n    return 2\ndf["b"] = double(df["a"])'
            ),
        ),
        # changed in place, and replaced before the step
        (
            'names = ["b"]\n\nnames.append("c")\n\nn = 1\n\nn = 2',
            "for name in names:\n    df[name] = n",
            'names = ["b"]\nnames.append("c")\nn = 2\nfor name in names:\n    df[name] = n',
        ),
        # the value of the moment
        (
            "x = 1\n\ny = x + 1\n\nx = 5",
            'df["b"] = x * y',
            'x = 1\ny = x + 1\nx = 5\ndf["b"] = x * y',
        ),
        ("from math import *", 'df["b"] = floor(2.5)', 'from math import *\ndf["b"] = floor(2.5)'),
        (
            "import numpy as numpy_",
            'df["b"] = numpy_.pi',
            'import numpy as numpy_\ndf["b"] = numpy_.pi',
        ),
        ("n = 0\nif True:\n    n = 1", 'df["b"] = n', 'n = 0\nif True:\n    n = 1\ndf["b"] = n'),
        # perhaps the loop does not run
        (
            "n = 10\nfor i in []:\n    n = i",
            'df["b"] = n',
            'n = 10\nfor i in []:\n    n = i\ndf["b"] = n',
        ),
        # bound by the step itself, but only after a function has read it
        (
            "k = 3",
            "def f(v):\n    return v * k\ndf['b'] = f(df['a'])\nk = 5",
            "k = 3\ndef f(v):\n    return v * k\ndf['b'] = f(df['a'])\nk = 5",
        ),
        # changed by calls
        (
            "xs = [1, 2, 3]\nlast = xs.pop()",
            'df["b"] = len(xs)',
            'xs = [1, 2, 3]\nlast = xs.pop()\ndf["b"] = len(xs)',
        ),
        (
            "def more(v):\n    v.append(1)\n\nxs = []\n\nmore(xs)",
            'df["b"] = len(xs)',
            'def more(v):\n    v.append(1)\nxs = []\nmore(xs)\ndf["b"] = len(xs)',
        ),
        # nothing the step uses
        (
            "import re\nrate = 2",
            'df["b"] = [len(rate) for rate in "abc"]',
            'df["b"] = [len(rate) for rate in "abc"]',
        ),
        # functions that work on the table by its name
        (
            "def add():\n    df['b'] = 1",
            "add()",
            "def add():\n    df['b'] = 1\nadd()",
        ),
    ],
)
def test_import_keeps_definitions_for_the_steps_using_them(
    definitions: str, text: str, code_: str
) -> None:
    """Custom steps failed: imports were dropped, constants and functions steps of their own."""
    script = f"{READ}{definitions}\n\n{text}\n"
    records = _import_like_python(script)
    assert len(records) == 2
    assert records[1] == code.CustomCode.record(code=code_)


def test_import_keeps_definitions_before_the_first_table_and_of_other_steps() -> None:
    script = (
        "import re\nimport pandas as pd\n\ndef double(v):\n    return v * 2\n\n"
        + READ
        + "k = 3\ndf['c'] = double(df['a']) * k\n\n"
        + "df['d'] = df['a'].map(lambda v: re.escape(str(v))) + str(k)\n"
    )
    records = _import_like_python(script)
    assert [r.op_id for r in records] == ["inline_data", "custom_code", "custom_code"]
    assert records[2].params.model_dump()["code"].startswith("import re\nk = 3\ndf['d']")


def test_import_follows_a_changed_list_with_two_names() -> None:
    text = "xs = [1]\nys = xs\n\nxs.append(2)\nxs = [10]\ndf['b'] = len(xs)\n\ndf['c'] = len(ys)\n"
    *_, last = _import_like_python(READ + text)
    text = "xs = [1]\nys = xs\nxs.append(2)\ndf['c'] = len(ys)"
    assert last == code.CustomCode.record(code=text)
    # a call that may change its argument, but has the table: the list can still be used
    _import_like_python(f"{READ}xs = [1, 2, 3]\n\ndf.insert(0, 'z', xs)\n\ndf['c'] = xs\n")


@pytest.mark.parametrize(
    "text",
    [
        f"df = 10\nk = df + 1\n\n{READ}df['b'] = k",  # was a number before it was the table
        f"{READ}k = [1, 2]\n\ndf['b'] = k.pop()\n\ndf['c'] = len(k)",
    ],
)
def test_import_refuses_values_that_later_steps_cannot_have(session: Session, text: str) -> None:
    with pytest.raises(parser.ParseError, match="custom code needs a value of"):
        parser.parse(f"import pandas as pd\n\n{text}\n", session.registry)


def test_values_of_a_table_are_not_repeated_in_later_steps(session: Session) -> None:
    """Computed again in the later step they could be other values."""
    text = "total = 0\n\ntotal = df['a'].sum()\n\ndf['c'] = total"
    with pytest.raises(parser.ParseError, match=r"line 9: .*multiple tables or values"):
        parser.parse(READ + text, session.registry)
    text = "k = total = 0\n\nk, total = 1, df['a'].sum()\n\ndf['c'] = total + k"
    *_, last = parser.parse(READ + text, session.registry).records
    assert last == code.CustomCode.record(code="df['c'] = total + k")


def test_calls_that_no_step_uses_stay_steps(session: Session) -> None:
    text = "import os\n\nn = 1\n\nhere = os.getcwd()\n\ndf = df.head(n)"
    records = parser.parse(READ + text, session.registry).records
    assert records[1] == code.CustomCode.record(code="import os\nhere = os.getcwd()")
    assert len(records) == 3


@pytest.mark.parametrize(
    "text",
    ["k = 1", "import re", "def f():\n    return 1", "print(1)", "d = df\nk = 1\ndf = d"],
)
def test_custom_code_without_a_table_comes_back(session: Session, text: str) -> None:
    source = session.add(sources.InlineData.record(data={"a": [1, 2]}))
    session.add(code.CustomCode.record(code=text), [source.id])
    with Session() as other:
        nodes = other.import_script(session.code())
        assert [n.record for n in nodes] == [n.record for n in session.nodes()]


READ_FILE = 'df = pd.read_csv("a.csv")\n'


@pytest.mark.parametrize(
    ("text", "ops"),
    [
        (f'{READ_FILE}df["y"] = df["x"] * 2', ["read_csv", "custom_code"]),
        (f'{READ_FILE}df = df.head(5)\ndf["y"] = df["x"]', ["read_csv", "head", "custom_code"]),
        ('PATH = "a.csv"\ndf = pd.read_csv(PATH)', ["read_csv"]),
        ('D = "."\nN = "a"\ndf = pd.read_csv(f"{D}/{N}" + ".csv")', ["read_csv"]),
        (f'n = 1\ncols = ["x"]\n\n{READ_FILE}\ndf = df[cols].head(n)', ["read_csv", "custom_code"]),
        (f'n = 1\ncols = ["x"]\n\n{READ_FILE}\ndf = df[cols]', ["read_csv", "select_columns"]),
        (f'pd.set_option("display.max_rows", 60)\n\n{READ_FILE}', ["read_csv", "custom_code"]),
        (f"def double(v):\n    return v * 2\n\n{READ_FILE}", ["read_csv"]),
        ('df = pd.read_csv("a.csv").query("x > 1")', ["read_csv", "filter_rows"]),
        (
            'df = (\n    pd.read_csv("a.csv")  # é\n    .assign(ä=lambda d: d.x)\n)\ndf["b"] = 1',
            ["read_csv", "custom_code", "custom_code"],
        ),
        ('df = pd.read_csv("a.csv")[["x"]].groupby("x").size().reset_index()', None),
        (f'{READ_FILE}df = df.head(2).loc[:, ["x"]]', ["read_csv", "custom_code"]),
        (f'{READ_FILE}b = df.head(2).loc[:, ["x"]]\ndf = b.head(1)', None),
        # a second table
        (
            f'{READ_FILE}\nb = pd.read_csv("a.csv")\nb["q"] = 5\n\ndf = df.merge(b, on=["x"])',
            ["read_csv", "read_csv", "custom_code", "merge"],
        ),
        (
            f'{READ_FILE}\nb = pd.read_csv("a.csv").assign(q=5)\n\ndf = df.merge(b, on=["x"])',
            ["read_csv", "read_csv", "custom_code", "merge"],
        ),
        (
            (
                f'{READ_FILE}\nb = pd.read_csv("a.csv").groupby("x", as_index=False).size()\n\n'
                'df = df.merge(b, on=["x"])'
            ),
            ["read_csv", "custom_code"],
        ),
    ],
)
def test_import_of_code_around_the_first_read(
    text: str, ops: list[str] | None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused: something before the first read, right below it or chained to it."""
    monkeypatch.chdir(tmp_path)
    pd.DataFrame({"x": [1, 2, 3]}).to_csv("a.csv", index=False)
    records = _import_like_python(f'"""My analysis."""\nimport pandas as pd\n\n{text}\n')
    assert ops is None or [r.op_id for r in records] == ops


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ('df["y"] = 1\n\ndf = pd.read_csv("a.csv")', 3),
        ("k = 1\ndf = load()\n\ndf['y'] = 1", 4),
        ('PATH = "a.csv"\ndf = pd.DataFrame({"x": range(3)})\ndf["y"] = 1', 4),
        ("def load():\n    return 1", 3),
        ('df = print("start")\n\ndf = pd.read_csv("a.csv")', 3),  # not a step on the table
        ('df = 5\nprint(df)\n\ndf = pd.read_csv("a.csv")', 4),
    ],
)
def test_import_names_the_line_it_does_not_understand(
    session: Session, text: str, line: int
) -> None:
    with pytest.raises(parser.ParseError, match="no 'df'") as info:
        parser.parse(f"import pandas as pd\n\n{text}\n", session.registry)
    assert info.value.lineno == line


def test_changed_constants_are_not_written_out(session: Session) -> None:
    text = "cols = []\n\nother = cols\nother.append('b')\n\ncols.append('a')\n\ndf = df[other]"
    nodes = session.import_script(READ + text)
    assert list(session.materialize(nodes[-1].id).columns) == ["b", "a"]


@pytest.mark.parametrize(
    "text",
    [
        "raw = df\n\ndf['a'] = df['a'] * 2\n\nresult = pd.concat([df, raw], ignore_index=True)",
        "raw = df\ndf['a'] = df['a'] * 2\n\nresult = raw.head(2)",
        "raw = df\n\ndf.drop(columns=['a'], inplace=True)\n\nresult = raw.head(2)",
        "raw = df\n\nraw['a'] = 5\n\nresult = df.head(2)",
        # changed, then replaced
        "raw = df\n\ndf['a'] = 5\ndf = df[df['b'] * 2 > 8]\n\nresult = raw.head(3)",
        "raw = df\ndf['a'] = 5\ndf = df.head(1)\ndf['a'] = 6\n\nresult = raw.head(3)",
        # next to definitions
        "import math\nraw = df\nk = 2\n\ndf['a'] = df['a'] * k\n\nresult = raw.head(2)",
        # a block with two tables
        "import math\nraw = df.copy()\ndf['a'] = math.pi\n\nresult = raw.head(2)",
        "raw = df\nraw['a'] = 7\nother = df.copy()\n\nresult = df.head(2)",
        # another table
        "raw = df.copy()\n\ndf['a'] = 5\n\nresult = raw.head(2)",
        "raw = df\n\ndf = df.head(1)\n\ndf['a'] = 5\n\nresult = raw.head(3)",
        "raw = df\n\ndf = df.assign(a=5)\ndf['b'] = 6\n\nresult = raw.head(3)",
        "raw = df\n\nraw = df.head(1)\n\ndf['a'] = 5\n\nresult = raw.head(3)",
    ],
)
def test_import_knows_two_names_of_one_table(session: Session, text: str) -> None:
    """A change in place did not reach the other name."""
    ns: dict = {}
    exec(READ + text, ns)
    nodes = session.import_script(READ + text)
    assert session.materialize(nodes[-1].id).to_dict("list") == ns["result"].to_dict("list")


def test_import_refuses_what_it_cannot_follow_for_two_names(session: Session) -> None:
    text = "raw = df\n\nfor i in [1]:\n    df['a'] = i\n    df = df.head(2)\n\nresult = raw.head(1)"
    with pytest.raises(parser.ParseError, match="line 7: 'raw' is the same table as 'df'"):
        parser.parse(READ + text, session.registry)
    parser.parse(READ + text.removesuffix("raw.head(1)") + "df.head(1)", session.registry)
