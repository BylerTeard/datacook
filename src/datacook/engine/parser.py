"""Parse a script back into op records (the code view's edit path).

Statements produced by `codegen` are recognised by the ops' `from_code`. The script is read
in blocks separated by blank lines (codegen writes one step per block). A block whose
statements are all recognised becomes one step per statement; any other block becomes one
`CustomCode` step (with the comment lines in and right after the block; the first comment
line of a block is the step's label). Its table is the one variable of an earlier step the
block reads, its result that variable if the block changes it, else the last variable it
assigns (`_flow`); with both (`df["b"] = 1` + `new = df[...]`) it becomes two steps. Plain
aliases (`a = b`, `a = b.copy(deep=False)`) only rebind names; after `a = b` both are the same
table, so a custom step that changes one of them in place is the step of both. Custom code on
a branch variable (or with blank lines, only comments, or a result that is not seen to be in
`df`) is generated as `def custom_step(df): ...` + `out = custom_step(var.copy(deep=False))` and
parsed back; code that needs a module of its own (star and `__future__` imports, `global`) is
in the function as a text for `exec`. The plot blocks of an exported script are skipped
(`# Plot: ...` blocks and the final `plt.show()`; the plots themselves are not read back).
The line that turns -0.0 into 0.0 at the end of a step's block (`codegen.ZEROS_CODE`) is no step
of its own but a mark of that step (`OpRecord.zeros`).

A step's code has `df`, `pd` and `np` only, so imports, constants, functions and other
statements that define names without a table (`engine.definitions`) are put at the top of the
code of each custom step that uses them. A block of nothing but such statements is no step,
unless one of them calls something and no step uses it. Constants are also written out where
that makes a statement an op's (`PATH = "a.csv"`, `pd.read_csv(PATH)`).

Custom code needs a table. So until there is one, each statement is taken by itself, up to the
first that is custom code on a table made above it in the block; a chain that starts with a
reader (`pd.read_csv("a.csv").query("x > 1")`) becomes the reader and the rest; and statements
that only do something (`pd.set_option(...)`) become one custom step after the first table.
"""

import ast
from dataclasses import dataclass, field, replace
import re
from typing import TYPE_CHECKING

import pydantic

from datacook import i18n
from datacook.engine.codegen import ZEROS_CODE
from datacook.engine.definitions import Definitions, names_of
from datacook.engine.ops import Match, OpRecord, base
from datacook.engine.ops.code import FUNCTION, VAR, CustomCode, dedent_body, module_code


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

    from datacook.engine.ops import Op
    from datacook.engine.registry import Registry


_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_MUTATING_METHODS = frozenset({"insert", "pop", "update"})
_TABLE_METHODS = frozenset({
    "assign", "astype", "convert_dtypes", "drop", "drop_duplicates", "dropna", "fillna",
    "filter", "head", "melt", "merge", "pipe", "query", "rename", "replace", "reset_index",
    "sample", "set_index", "sort_index", "sort_values", "tail",
})  # fmt: skip
"""DataFrame methods that give a table (`pipe`: as a rule)."""


def _split_lines(text: str) -> list[str]:
    """Split `text` on Python line endings only (not U+2028, form feed, ...)."""
    if not text:
        return []
    lines = _LINE_BREAK.split(text)
    if lines[-1] == "":
        lines.pop()
    return lines


def _target_root(node: ast.expr) -> str | None:
    """Root variable name of a subscript or attribute target (`x[...]` / `x.loc[...]`)."""
    if not isinstance(node, (ast.Subscript, ast.Attribute)):
        return None
    cur: ast.expr = node.value
    while isinstance(cur, (ast.Subscript, ast.Attribute)):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None


def _stmt_bindings(stmt: ast.stmt) -> set[str]:
    """Names bound at module level by `stmt`."""
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                found.add(node.name)
                return
            case (
                ast.Lambda() | ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp()
            ):
                return
            case ast.Import() | ast.ImportFrom():
                for alias in node.names:
                    found.add(alias.asname or alias.name.split(".")[0])
                return
            case ast.Name(ctx=ast.Store() | ast.Del()):
                found.add(node.id)
            case ast.ExceptHandler(name=str() as name) | ast.MatchAs(name=str() as name):
                found.add(name)
            case ast.MatchStar(name=str() as name) | ast.MatchMapping(rest=str() as name):
                found.add(name)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(stmt)
    return found


def _stmt_loads(stmt: ast.stmt) -> list[str]:
    """Names loaded in `stmt` (in order, skipping names bound locally in nested scopes)."""
    loaded: list[str] = []

    def visit(node: ast.AST, shadowed: frozenset[str]) -> None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in shadowed:
                loaded.append(node.id)
            return
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            visit(ast.Name(node.target.id, ast.Load()), shadowed)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            params = [
                a.arg
                for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                if a is not None
            ]
            for d in (*args.defaults, *(x for x in args.kw_defaults if x is not None)):
                visit(d, shadowed)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    visit(dec, shadowed)
                local = set(params)
                for s in node.body:
                    local |= _stmt_bindings(s)
                inner = shadowed | local
                for s in node.body:
                    visit(s, inner)
            else:
                visit(node.body, shadowed | set(params))
            return
        if isinstance(node, ast.ClassDef):
            for base_expr in (*node.bases, *node.decorator_list):
                visit(base_expr, shadowed)
            for kw in node.keywords:
                visit(kw.value, shadowed)
            local = set().union(*(_stmt_bindings(s) for s in node.body))
            inner = shadowed | local
            for s in node.body:
                visit(s, inner)
            return
        if isinstance(node, _COMPREHENSIONS):
            inner = set(shadowed)
            for gen in node.generators:
                visit(gen.iter, frozenset(inner))
                inner |= _stmt_bindings(ast.Expr(gen.target))
                for cond in gen.ifs:
                    visit(cond, frozenset(inner))
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, ast.comprehension):
                    visit(child, frozenset(inner))
            return
        for child in ast.iter_child_nodes(node):
            visit(child, shadowed)

    visit(stmt, frozenset())
    return loaded


def _stmt_mutations(stmt: ast.stmt) -> set[str]:
    """Variables modified in place by `stmt` (outside nested scopes)."""
    mutated: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, _SCOPES):
            return
        match node:
            case ast.Assign(targets=targets):
                for t in targets:
                    if (root := _target_root(t)) is not None:
                        mutated.add(root)
            case ast.AugAssign(target=target) | ast.AnnAssign(target=target):
                if (root := _target_root(target)) is not None:
                    mutated.add(root)
            case ast.Delete(targets=targets):
                for t in targets:
                    if (root := _target_root(t)) is not None:
                        mutated.add(root)
            case ast.Call(func=ast.Attribute(value=ast.Name(id=name), attr=attr), keywords=kws):
                if attr in _MUTATING_METHODS or any(
                    kw.arg == "inplace"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in kws
                ):
                    mutated.add(name)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(stmt)
    return mutated


@dataclass(slots=True)
class _Flow:
    """The variables a custom block works on."""

    reads: list[str] = field(default_factory=list)
    """Variables of earlier steps it reads."""
    changed: set[str] = field(default_factory=set)
    """Those of them it modifies in place or assigns, also in an `if` or a loop."""
    assigned: list[str] = field(default_factory=list)
    """Names assigned by its own statements, the last one last."""
    names: set[str] = field(default_factory=set)
    """All names it binds."""
    aliases: dict[str, str] = field(default_factory=dict)
    """`new = df`: another name of the same table, and changed in place."""

    @property
    def output(self) -> str:
        """The variable with the block's result."""
        table = self.reads[0] if self.reads else VAR
        return table if table in self.changed or not self.assigned else self.assigned[-1]


def _flow(block: Sequence[ast.stmt], bound: Collection[str]) -> _Flow:
    flow = _Flow()
    same: dict[str, str] = {}
    for stmt in block:
        bindings = _stmt_bindings(stmt)
        names = names_of([stmt])  # without those it binds first (`for x in ...: print(x)`)
        loads = [name for name in _stmt_loads(stmt) if name in names.now | names.later]
        for name in loads:
            if name in bound and name not in flow.names and name not in flow.reads:
                flow.reads.append(name)
        for name in _stmt_mutations(stmt):
            if name in flow.reads and name not in flow.names:
                flow.changed.add(name)
            elif name in same:
                flow.aliases[name] = same[name]
        flow.changed |= bindings.intersection(flow.reads)
        for name in bindings:
            same.pop(name, None)
            flow.aliases.pop(name, None)
        targets: list[str] = []
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Name(id=table)):
                targets = [name]
                if table in flow.reads and table not in flow.names:
                    same[name] = table
            case ast.Assign():
                targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            case ast.AugAssign(target=ast.Name(id=name)) | ast.AnnAssign(target=ast.Name(id=name)):
                targets = [name]
        flow.assigned = [n for n in flow.assigned if n not in targets] + targets
        flow.names |= bindings
    return flow


def _second_result(block: Sequence[ast.stmt], bound: Collection[str]) -> int | None:
    """Where the part of a custom block starts that makes a table of its own.

    `df["b"] = 1` + `new = df[...]` changes one table and makes another, a step has one
    result. None: there is no such part, or it needs other names of the code before it.
    """
    for i in range(len(block) - 1, 0, -1):
        if not isinstance(block[i], ast.Assign):
            continue
        before = _flow(block[:i], bound)
        if len(before.reads) != 1 or before.aliases:
            continue
        tables = {*bound, before.output} - (before.names - {before.output})
        after = _flow(block[i:], tables)
        loads = {name for stmt in block[i:] for name in _stmt_loads(stmt)}
        if (
            len(after.reads) == 1
            and after.output not in {*after.reads, *before.reads, before.output}
            and not (loads & before.names) - {before.output}
        ):
            return i
    return None


class _Objects:
    """Which names of a script stand for the same object (`raw = df`)."""

    def __init__(self, names: Iterable[str]) -> None:
        self.of = {name: i for i, name in enumerate(names)}
        self._next = len(self.of)

    def copy(self) -> _Objects:
        result = _Objects(())
        result.of, result._next = dict(self.of), self._next
        return result

    def new(self, *names: str) -> None:
        """`names` stand for a new object now."""
        self.of.update(dict.fromkeys(names, self._next))
        self._next += 1

    def same(self, name: str) -> set[str]:
        """All names of the object behind `name`, that one included."""
        return {n for n, number in self.of.items() if number == self.of[name]}

    def run(self, stmt: ast.stmt) -> None:
        """Follow the names that `stmt` binds."""
        match stmt:
            case ast.Assign(targets=targets, value=ast.Name(id=other)) if other in self.of:
                number = self.of[other]
                self.of.update({t.id: number for t in targets if isinstance(t, ast.Name)})
            case ast.Assign(targets=targets) if all(isinstance(t, ast.Name) for t in targets):
                self.new(*(t.id for t in targets if isinstance(t, ast.Name)))
            case _:
                for name in _stmt_bindings(stmt):
                    self.new(name)


def _read_later(name: str, stmts: Sequence[ast.stmt]) -> bool:
    """Whether `stmts` use the present value of `name`."""
    for stmt in stmts:
        names = names_of([stmt])
        if name in names.now | names.later:
            return True
        if name in _stmt_bindings(stmt):
            return False
    return False


def is_table_step(code: str) -> bool:
    """Whether custom code written as plain statements is read back as one step on `df`."""
    try:
        block = ast.parse(code).body
    except SyntaxError:
        return True
    flow = _flow(block, {VAR})
    return (
        VAR in flow.reads
        and flow.output == VAR
        and not flow.aliases
        and _second_result(block, {VAR}) is None
        and not _defines_only(block, {VAR})
    )


@dataclass(frozen=True, slots=True)
class _Chain:
    """A chain of calls in two parts."""

    head: tuple[type[Op], Match]
    rest: str


def _with_name(lines: Sequence[str], stmt: ast.stmt, node: ast.expr, name: str) -> str:
    """The code of `stmt` with `name` in place of its part `node`."""
    end = stmt.end_lineno or stmt.lineno
    data = [line.encode() for line in lines[:end]]
    data[end - 1] = data[end - 1][: stmt.end_col_offset]
    first, last = node.lineno - 1, (node.end_lineno or node.lineno) - 1
    tail = data[last][node.end_col_offset :]
    data[first : last + 1] = [data[first][: node.col_offset] + name.encode() + tail]
    data[stmt.lineno - 1] = data[stmt.lineno - 1][stmt.col_offset :]
    return b"\n".join(data[stmt.lineno - 1 :]).decode()


def _origin(known: Definitions, stmt: ast.stmt) -> int:
    """The line that needs a look when `stmt` works on a table that no op reads or makes."""
    names = names_of([stmt])
    wanted = names.now | names.later
    made = (i for i in known.items if i.runs_code and i.names.binds & wanted)
    return next((item.stmt.lineno for item in made), stmt.lineno)


def _defines_only(block: Sequence[ast.stmt], tables: Collection[str]) -> bool:
    """Whether the statements only give names: definitions and other names of tables."""
    tables = dict.fromkeys(tables, 0)
    known = Definitions(CustomCode.imports)
    for stmt in block:
        if (alias := _alias(stmt, tables)) is not None:
            tables[alias[0]] = 0
        elif not known.defines(stmt, tables):
            return False
        known.add(stmt, "", of_table=alias is not None)
    return True


class ParseError(ValueError):
    def __init__(self, message: str, lineno: int | None = None) -> None:
        self.message = message
        self.lineno = lineno
        super().__init__(f"line {lineno}: {message}" if lineno else message)


@dataclass(frozen=True, slots=True)
class Step:
    record: OpRecord
    parents: tuple[int, ...]
    """Indexes into `ParsedScript.steps`; negative: `-1 - i` = the i-th pre-bound input."""
    output: str
    name: str | None
    lineno: int
    end_lineno: int


@dataclass(slots=True)
class ParsedScript:
    steps: list[Step] = field(default_factory=list)
    variables: dict[str, int] = field(default_factory=dict)
    """Variable name -> step index at the end of the script."""

    @property
    def records(self) -> list[OpRecord]:
        return [s.record for s in self.steps]


def _start(stmt: ast.stmt) -> int:
    """First line of `stmt`, including its decorators."""
    decorators = getattr(stmt, "decorator_list", ())
    return min([stmt.lineno, *(d.lineno for d in decorators)])


def _zeros_line(stmt: ast.stmt) -> str | None:
    """`x` for the line `codegen.ZEROS_CODE` on `x`."""
    assign = base.assignment(stmt)
    if assign is None or not base.same_block([stmt], ZEROS_CODE.format(assign[0])):
        return None
    return assign[0]


def _uncopy(value: ast.expr) -> ast.expr:
    """`x` for `x.copy(deep=...)`, else `value`."""
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "copy"
        and not value.args
        and all(kw.arg == "deep" for kw in value.keywords)
    ):
        return value.func.value
    return value


def _alias(stmt: ast.stmt, bound: dict[str, int]) -> tuple[str, str] | None:
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return None
    value = _uncopy(stmt.value)
    if isinstance(value, ast.Name) and value.id in bound:
        return stmt.targets[0].id, value.id
    return None


def _other_kind(error: Exception) -> bool:
    """Whether an op's params reject the kind of an argument, not its value.

    pandas takes several kinds for many arguments (a list of new values, `labels=False`, a
    text for a number), empty lists (`df[[]]`) and empty texts (`str.contains("")`): valid
    code that the op cannot express, so it is not this op. `kind="bogus"` is an error.
    """
    return isinstance(error, pydantic.ValidationError) and any(
        e["type"].endswith(("_type", "_parsing"))
        or (e["type"] == "literal_error" and isinstance(e["input"], (list, tuple, dict)))
        or (e["type"] in ("too_short", "string_too_short") and not e["input"])
        for e in error.errors(include_url=False, include_context=False)
    )


def parse(
    text: str,
    registry: Registry[type[Op]],
    inputs: Sequence[str] = (),
) -> ParsedScript:
    """Parse `text`; `inputs` are variable names bound before the script starts."""
    try:
        module = ast.parse(text)
    except SyntaxError as e:
        raise ParseError(e.msg, e.lineno) from e
    result, unused = _parse(text, module, registry, inputs, frozenset())
    if unused:  # calls no step has: they get steps of their own
        result, _unused = _parse(text, module, registry, inputs, unused)
    return result


def _parse(
    text: str,
    module: ast.Module,
    registry: Registry[type[Op]],
    inputs: Sequence[str],
    own_steps: frozenset[ast.stmt],
) -> tuple[ParsedScript, frozenset[ast.stmt]]:
    """The steps, and the statements that call something but are in none of them.

    `own_steps`: statements that are not left out though they only define names.
    """
    lines = _split_lines(text)
    ops = list(registry)
    result = ParsedScript()
    bound: dict[str, int] = {name: -1 - i for i, name in enumerate(inputs)}
    objects = _Objects(inputs)
    known = Definitions(CustomCode.imports)
    pending: list[ast.stmt] = []
    """Statements before the first table that only do something."""

    def comment_above(lineno: int) -> str | None:
        """`label` if line lineno-1 is `# label` and starts a block (blank line before)."""
        idx = lineno - 2
        if idx < 0 or not lines[idx].lstrip().startswith("#"):
            return None
        if idx > 0 and lines[idx - 1].strip():
            return None
        return lines[idx].lstrip()[1:].strip() or None

    def step_name(label: str | None, op: type[Op]) -> str | None:
        if (
            label is None
            or label == str(op.title)
            or label in i18n.all_translations(op.title.msgid)
        ):
            return None
        return label

    def is_comment(lineno: int) -> bool:
        return lines[lineno - 1].lstrip().startswith("#")

    def source(stmt: ast.stmt, *, comments: bool) -> str:
        """The lines of `stmt` and the comment lines above it (or only its own part)."""
        start, end = _start(stmt), stmt.end_lineno or stmt.lineno
        before = lines[start - 1].encode()[: stmt.col_offset] if start == stmt.lineno else b""
        after = lines[end - 1].encode()[stmt.end_col_offset or 0 :].strip()
        if before.strip() or (after and not after.startswith(b"#")):
            return ast.get_source_segment(text, stmt) or ast.unparse(stmt)
        while comments and start > 1 and is_comment(start - 1):
            start -= 1
        return "\n".join(lines[start - 1 : end])

    def remember(block: Sequence[ast.stmt], *, of_table: bool = False) -> None:
        """Keep the statements of a step for the custom steps after it that use their names."""
        n = len(known.items)
        for i, stmt in enumerate(block):
            unique = of_table or not known.defines(stmt, bound)
            known.add(stmt, source(stmt, comments=i > 0), of_table=unique, by_op=of_table)
        for item in known.items[n:]:
            item.used = True

    def definitions(block: list[ast.stmt]) -> bool:
        """Remember a block that only defines names. False (nothing done): it does more."""
        mark = known.mark()
        for stmt in block:
            if (
                stmt in own_steps
                or not known.defines(stmt, bound)
                or recognise(stmt, bound) is not None
                or chained(stmt, bound) is not None
            ):
                known.back(mark)
                return False
            known.add(stmt, source(stmt, comments=True), of_table=False)
        return True

    def not_understood(lineno: int) -> ParseError:
        msg = f"statement not understood, and there is no {VAR!r} to run it on as custom code"
        return ParseError(msg, lineno)

    def rename(stmt: ast.stmt, name: str, table: str) -> None:
        bound[name] = bound[table]
        objects.run(stmt)  # a new object for `name = table.copy()`

    def add_step(
        record: OpRecord,
        inputs: Sequence[str],
        output: str,
        name: str | None,
        span: tuple[int, int],
    ) -> None:
        parents = tuple(bound[v] for v in inputs)
        result.steps.append(Step(record, parents, output, name, *span))
        bound[output] = len(result.steps) - 1
        objects.new(output)
        if pending:  # now there is a table to run them on
            block = pending[:]
            pending.clear()
            needed = known.needed(names_of(block), bound)
            for names in (names_of(block), *(item.names for item in needed.definitions)):
                if {output, VAR} & (names.now | names.binds | names.maybe):
                    raise not_understood(block[0].lineno)  # another value than the table
            for item in needed.definitions:
                item.used = True
            before = [i.source for i in needed.definitions if i.stmt not in block]
            code = "\n".join([*before, *(source(stmt, comments=True) for stmt in block)])
            record = OpRecord(CustomCode.id, CustomCode.Params(code=code))
            end = block[-1].end_lineno or block[-1].lineno
            add_step(record, [output], output, None, (block[0].lineno, end))

    def custom(block: list[ast.stmt], rest: Sequence[ast.stmt], written: str | None = None) -> None:
        """A custom step of `block` (with the code `written` instead of the script's lines)."""
        first, last = block[0], block[-1]
        flow = _flow(block, bound)
        needed = known.needed(names_of(block), bound)
        if needed.lost:
            names = ", ".join(repr(n) for n in sorted(needed.lost))
            msg = f"custom code needs a value of {names} that it cannot take from the other steps"
            raise ParseError(msg, first.lineno)
        flow.reads += [name for name in needed.tables if name not in flow.reads]
        if len(flow.reads) > 1:
            names = ", ".join(repr(n) for n in flow.reads)
            msg = f"cannot import custom code using multiple tables or values ({names})"
            raise ParseError(msg, first.lineno)
        if not flow.reads and VAR not in bound:
            if not bound:
                raise not_understood(first.lineno)
            flow.reads.append(max(bound, key=lambda name: bound[name]))  # the latest table
        input_var = flow.reads[0] if flow.reads else VAR
        output = flow.output if flow.reads else VAR
        # the code: the block with the comment lines right above it (but the first one after
        # a blank line, the label) and right after it (up to a blank line)
        start, end = _start(first), last.end_lineno or last.lineno
        while written is None and start > 1 and is_comment(start - 1):
            start -= 1
        label = None
        if start < _start(first) and (start == 1 or not lines[start - 2].strip()):
            label = lines[start - 1].lstrip()[1:].strip() or None
            start += 1
        while written is None and end < len(lines) and is_comment(end + 1):
            end += 1
        own = [written] if written is not None else lines[start - 1 : end]
        code = "\n".join([*needed.code, *own])
        for item in needed.definitions:
            item.used = True
        if input_var != VAR:
            code = f"{input_var} = {VAR}\n{code}"
        if output != VAR:
            code += f"\n{VAR} = {output}"
            # a value (`total = df["a"].sum()`) leaves the table as it is, unless a later
            # step takes it for a table: that has to fail, not to go on with the whole table
            if output != input_var and not _read_later(output, rest):
                code += f" if isinstance({output}, pd.DataFrame) else {input_var}"
        record = OpRecord(CustomCode.id, CustomCode.Params(code=code))
        name = step_name(label, CustomCode)
        result.steps.append(Step(record, (bound[input_var],), output, name, start, end))
        remember(block)
        before = set(bound)
        for stale in flow.names:
            bound.pop(stale, None)
        bound[output] = len(result.steps) - 1
        for stmt in block:
            objects.run(stmt)
        for other in objects.same(output) - {output}:
            if other in before or _read_later(other, rest):
                bound[other] = bound[output]

    def second_name(block: list[ast.stmt], rest: Sequence[ast.stmt]) -> int | None:
        """Where a custom block has to be split for a second name of its table.

        `df["a"] = 1` + `df = df.head(2)`: another name of the table (`raw = df`) has the
        result of the first part, `df` that of the second. After the first statement, if the
        block changes or names a table that is not its result (`old = df.copy()`).
        """
        names = objects.copy()
        changed: set[int] = set()
        renamed: set[str] = set()
        for i, stmt in enumerate(block):
            changes = {names.of[n] for n in _stmt_mutations(stmt) if n in names.of}
            bindings = _stmt_bindings(stmt)
            for name in sorted(bindings & names.of.keys()):
                others = sorted(names.same(name) - bindings)
                if not any(_read_later(n, [*block[i + 1 :], *rest]) for n in others):
                    continue
                if names.of[name] in changed:
                    return i
                if names.of[name] in changes:
                    msg = f"{others[0]!r} is the same table as {name!r}, which is changed here"
                    raise ParseError(f"{msg} and replaced in one statement", stmt.lineno)
            changed |= changes
            names.run(stmt)
            renamed -= bindings
            if (alias := _alias(stmt, {**bound, **dict.fromkeys(renamed, 0)})) is not None:
                renamed.add(alias[0])
        result = names.same(output) if (output := _flow(block, bound).output) in names.of else ()
        lost = {n for n in renamed if _read_later(n, rest)}
        lost |= {n for n in bound if names.of.get(n) in changed}
        return 1 if len(block) > 1 and lost - set(result) else None

    def recognise(stmt: ast.stmt, scope: dict[str, int]) -> tuple[type[Op], Match] | None:
        """The op with the code `stmt`, as it is or with the script's constants written out."""
        if (found := recognise_as_is(stmt, scope)) is not None:
            return found
        written_out = known.with_constants(stmt, scope)
        try:
            return recognise_as_is(written_out, scope) if written_out is not None else None
        except ParseError:
            return None

    def chained(stmt: ast.stmt, scope: dict[str, int]) -> _Chain | None:
        """The part a chain starts with, if an op reads that, and the rest.

        `df = pd.read_csv("a.csv").query("x > 1")`: `df = pd.read_csv("a.csv")` and
        `df = df.query("x > 1")`. Only a rest that gives a table, unless there is none yet.
        """
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(target := stmt.targets[0], ast.Name)
        ):
            return None
        names = names_of([stmt])
        if target.id in names.now | names.later:
            return None
        node = stmt.value
        while True:
            match node:
                case ast.Call(func=ast.Attribute(value=inner, attr=attr)):
                    if scope and attr not in _TABLE_METHODS:
                        return None
                case ast.Subscript(value=inner) | ast.Attribute(value=inner) if not scope:
                    pass
                case _:
                    return None
            node = inner
            head = ast.copy_location(ast.Assign([target], node), stmt)
            if (found := recognise(head, scope)) is not None:
                return _Chain(found, _with_name(lines, stmt, node, target.id))

    def recognise_as_is(stmt: ast.stmt, scope: dict[str, int]) -> tuple[type[Op], Match] | None:
        # an op rejecting the arguments may just be the wrong op for a call that several
        # ops generate (`df.sort_values(...)`): report the error only if no op matches
        error: ParseError | None = None
        for op in ops:
            try:
                found = op.from_code(stmt, scope)
            except (ValueError, TypeError, pydantic.ValidationError) as e:
                if error is None and not _other_kind(e):
                    error = ParseError(f"{op.id}: {e}", stmt.lineno)
                    error.__cause__ = e
                continue
            if found is not None:
                if not op.takes(len(found.inputs)):
                    raise ParseError(f"{op.id} needs {op.inputs_text()} input(s)", stmt.lineno)
                return op, found
        if error is not None:
            raise error
        return None

    def recognise_block(
        block: list[ast.stmt], scope: dict[str, int]
    ) -> tuple[type[Op], Match] | None:
        error: ParseError | None = None
        for op in ops:
            try:
                found = op.from_block(block, scope)
            except (ValueError, TypeError, pydantic.ValidationError) as e:
                if error is None and not _other_kind(e):
                    error = ParseError(f"{op.id}: {e}", block[0].lineno)
                    error.__cause__ = e
                continue
            if found is not None:
                if not op.takes(len(found.inputs)):
                    raise ParseError(f"{op.id} needs {op.inputs_text()} input(s)", block[0].lineno)
                return op, found
        if error is not None:
            raise error
        return None

    def custom_function(block: list[ast.stmt]) -> bool:
        """`def custom_step(df): ... return df` + `out = custom_step(var.copy(deep=False))`.

        The codegen form (`CustomCode.to_code`); the body is every line between the `def`
        line and the final `return df`, comments included.
        """
        if len(block) != 2:  # noqa: PLR2004
            return False
        func, call = block
        assign = base.assignment(call)
        if not (
            isinstance(func, ast.FunctionDef)
            and func.name == FUNCTION
            and not func.decorator_list
            and lines[func.lineno - 1].strip() == f"def {FUNCTION}({VAR}):"
            and isinstance(ret := func.body[-1], ast.Return)
            and assign is not None
            and isinstance(value := assign[1], ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == FUNCTION
            and len(value.args) == 1
            and not value.keywords
            and isinstance(arg := _uncopy(value.args[0]), ast.Name)
            and arg.id in bound
        ):
            return False
        if isinstance(ret.value, ast.Name) and ret.value.id == VAR:
            code = dedent_body("\n".join(lines[func.lineno : ret.lineno - 1])).strip("\n")
        else:
            code = module_code(func)
        if not code or not code.strip():
            return False
        record = OpRecord(CustomCode.id, CustomCode.Params(code=code))
        name = step_name(comment_above(func.lineno), CustomCode)
        lineno, end_lineno = func.lineno, call.end_lineno or call.lineno
        result.steps.append(Step(record, (bound[arg.id],), assign[0], name, lineno, end_lineno))
        bound[assign[0]] = len(result.steps) - 1
        objects.new(assign[0])
        return True

    def is_plot(block: list[ast.stmt]) -> bool:
        """A `# Plot: <title>` block or the final `plt.show()` (codegen with plots)."""
        first = ast.unparse(block[0])
        label = comment_above(block[0].lineno)
        if label is not None and label.startswith("Plot: ") and "plt." in first:
            return True
        return len(block) == 1 and first == "plt.show()"

    def alone(block: list[ast.stmt]) -> int:
        """How many statements at the start of `block` are taken one by one (`take`).

        Without a table: all but custom code on a table made by the ones before. Else those
        that read files, if the rest does not work on the tables there were, or all, if they
        only give names (`raw = df`, `k = 1`).
        """
        mark = known.mark()
        scope = dict(bound)
        count, reads_file, renames = 0, False, False
        for stmt in block:
            output = None
            if (alias := _alias(stmt, scope)) is not None:
                output, renames = alias[0], True
            elif (found := recognise(stmt, scope)) is not None:
                if bound and found[1].inputs:
                    break
                output, reads_file = found[1].output, True
            elif (chain := chained(stmt, scope)) is not None:
                output, reads_file = chain.head[1].output, True
            elif stmt in own_steps or not known.defines(stmt, scope):
                if scope:
                    break
                if known.needed(names_of([stmt]), scope).unknown:
                    raise not_understood(_origin(known, stmt))
            known.add(stmt, "", of_table=output is not None, by_op=output is not None)
            if output is not None:
                scope[output] = 0
            count += 1
        known.back(mark)
        if bound:
            if renames:
                return count if count == len(block) else 0
            names = names_of(block[count:])
            if not reads_file or (names.now | names.later | names.binds) & set(bound):
                return 0
        return count

    def take(stmt: ast.stmt, rest: Sequence[ast.stmt]) -> None:
        """Make steps of one statement at the start of a block, or keep it for later ones."""
        label = comment_above(stmt.lineno)
        span = (stmt.lineno, stmt.end_lineno or stmt.lineno)
        if (alias := _alias(stmt, bound)) is not None:
            remember([stmt], of_table=True)
            rename(stmt, *alias)
        elif (match := recognise(stmt, bound)) is not None:
            op, found = match
            remember([stmt], of_table=True)
            add_step(
                OpRecord(op.id, found.params),
                found.inputs,
                found.output,
                step_name(label, op),
                span,
            )
        elif (chain := chained(stmt, bound)) is not None:
            op, found = chain.head
            name = step_name(label, op)
            add_step(OpRecord(op.id, found.params), found.inputs, found.output, name, span)
            tail = ast.increment_lineno(ast.parse(chain.rest).body[0], stmt.lineno - 1)
            if (match := recognise(tail, bound)) is not None:
                op, found = match
                add_step(OpRecord(op.id, found.params), found.inputs, found.output, None, span)
                remember([stmt], of_table=True)
            else:
                custom([tail], rest, chain.rest)
        elif stmt not in own_steps and known.defines(stmt, bound):
            known.add(stmt, source(stmt, comments=True), of_table=False)
        else:
            known.add(stmt, source(stmt, comments=True), of_table=False)
            pending.append(stmt)
            known.items[-1].used = True

    def process(block: list[ast.stmt], rest: Sequence[ast.stmt]) -> None:
        if is_plot(block):
            return
        if custom_function(block):
            return
        if len(block) > 1 and (block_match := recognise_block(block, bound)) is not None:
            op, found = block_match
            first, last = block[0], block[-1]
            name = step_name(comment_above(first.lineno), op)
            span = (first.lineno, last.end_lineno or last.lineno)
            remember(block, of_table=True)
            add_step(OpRecord(op.id, found.params), found.inputs, found.output, name, span)
            return
        if definitions(block):
            return
        if n := alone(block):
            for i, stmt in enumerate(block[:n], 1):
                take(stmt, [*block[i:], *rest])
            if n < len(block):
                process(block[n:], rest)
            return
        # dry run: are all statements aliases or recognised ops?
        scope = dict(bound)
        plan: list[tuple[ast.stmt, tuple[type[Op], Match] | None]] = []
        for stmt in block:
            alias = _alias(stmt, scope)
            if alias is not None:
                scope[alias[0]] = scope[alias[1]]
                plan.append((stmt, None))
                continue
            match = recognise(stmt, scope)
            if match is None:
                if (start := second_name(block, rest) or _second_result(block, bound)) is not None:
                    process(block[:start], [*block[start:], *rest])
                    process(block[start:], rest)
                else:
                    custom(block, rest)
                return
            scope[match[1].output] = 0
            plan.append((stmt, match))
        for stmt, match in plan:
            remember([stmt], of_table=True)
            if match is None:
                alias = _alias(stmt, bound)
                assert alias is not None
                rename(stmt, *alias)
                continue
            op, found = match
            name = step_name(comment_above(stmt.lineno), op)
            span = (stmt.lineno, stmt.end_lineno or stmt.lineno)
            add_step(OpRecord(op.id, found.params), found.inputs, found.output, name, span)

    def process_block(block: list[ast.stmt], rest: Sequence[ast.stmt]) -> None:
        """`process`, but the last line of a step with -0.0 only marks that step."""
        table = _zeros_line(block[-1]) if len(block) > 1 else None
        if table is None:
            process(block, rest)
            return
        n = len(result.steps)
        process(block[:-1], [block[-1], *rest])
        index = bound.get(table, -1)
        if index < n:  # not made by a step of this block
            process(block[-1:], rest)
            return
        step = result.steps[index]
        end = block[-1].end_lineno or block[-1].lineno
        record = replace(step.record, zeros=True)
        result.steps[index] = replace(step, record=record, end_lineno=end)

    body = module.body
    # blocks: separated by blank lines (codegen writes one step per block)
    block: list[ast.stmt] = []
    for i, stmt in enumerate(body):
        if block:
            prev_end = block[-1].end_lineno or block[-1].lineno
            start = _start(stmt)
            first_line = start - 1 if comment_above(start) else start
            gap = lines[prev_end : first_line - 1]
            if any(not line.strip() for line in gap):
                process_block(block, body[i:])
                block = []
        block.append(stmt)
    if block:
        process_block(block, ())
    result.variables = {k: v for k, v in bound.items() if v >= 0}
    if not result.steps:
        items = [item.stmt for item in known.items if item.runs_code]
        items += [item.stmt for item in known.items if not item.is_import]
        if stmts := (pending or items):
            raise not_understood(stmts[0].lineno)
    return result, frozenset(item.stmt for item in known.unused())
