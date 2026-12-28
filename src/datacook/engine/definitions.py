"""What the statements of a script define for its later statements.

A custom code step runs with `df`, `pd` and `np` only, so the parser puts the imports,
constants and functions of the script that a step uses at the top of the step's code.
`names_of` says which names a statement binds, loads and changes, `Definitions` collects the
statements in order and finds the ones a step needs, with what those need in turn.
"""

# ruff: noqa: N815 (the names `ast.NodeVisitor` looks for)

import ast
import builtins
import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

_BUILTINS = frozenset(dir(builtins))
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_IMPORTS = (ast.Import, ast.ImportFrom)
_CHANGING_METHODS = frozenset({
    "add", "append", "appendleft", "clear", "difference_update", "discard", "extend",
    "extendleft", "insert", "intersection_update", "pop", "popitem", "popleft", "remove",
    "reverse", "rotate", "setdefault", "sort", "symmetric_difference_update", "update",
})  # fmt: skip
"""Methods of lists, dicts, sets and deques that change them."""
_CHANGING_FUNCTIONS = frozenset({"delattr", "next", "setattr"})
_SHOWING = (_BUILTINS | {"display"}) - _CHANGING_FUNCTIONS
"""Functions that leave their arguments as they are."""


@dataclass(slots=True)
class Names:
    """The module-level names of some statements."""

    binds: set[str] = field(default_factory=set)
    """Bound when the statements have run."""
    maybe: set[str] = field(default_factory=set)
    """Bound only on some path (in an `if`), or added to (`import os.path`)."""
    now: set[str] = field(default_factory=set)
    """Loaded while they run, before they bind them."""
    later: set[str] = field(default_factory=set)
    """Loaded by functions they define, when those are called."""
    changes: set[str] = field(default_factory=set)
    """Names of objects changed in place (`x[...] = 1`, `x.append(1)`)."""
    passed: set[str] = field(default_factory=set)
    """Names of objects perhaps changed by a call without a result (`random.shuffle(x)`)."""
    star: bool = False
    """`from module import *`"""


def names_of(stmts: Iterable[ast.AST]) -> Names:
    visitor = _Visitor(found := Names())
    called: set[str] = set()
    for stmt in stmts:
        visitor.visit(stmt)
        if _calls(stmt):  # perhaps such a function, before a later statement binds the name
            called |= found.later - found.binds
    found.later = (found.later - found.binds) | called
    return found


def _calls(stmt: ast.AST) -> bool:
    """Whether running `stmt` calls something."""
    return not isinstance(stmt, (*_IMPORTS, *_FUNCTIONS, ast.ClassDef)) and any(
        isinstance(node, ast.Call) for node in ast.walk(stmt)
    )


def _root(node: ast.expr) -> str | None:
    """`x` for `x.a[...].b`."""
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Starred)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


class _Visitor(ast.NodeVisitor):
    """Collects names in the order in which the code runs."""

    def __init__(self, names: Names) -> None:
        self.names = names

    def _bind(self, *names: str) -> None:
        self.names.binds.update(names)

    def _all(self, nodes: Iterable[ast.AST | None]) -> None:
        for node in nodes:
            if node is not None:
                self.visit(node)

    def _later(self, nodes: Iterable[ast.AST | None], local: Collection[str] = ()) -> None:
        """Names that `nodes`, code which does not run now, take from the module."""
        inner = Names()
        visitor = _Visitor(inner)
        visitor._all(nodes)
        declared = {
            name
            for node in nodes
            if node is not None
            for sub in ast.walk(node)
            if isinstance(sub, ast.Global)
            for name in sub.names
        }
        own = ({*local, *inner.binds, *inner.maybe}) - declared
        self.names.later |= (inner.now | inner.later | declared) - own
        self.names.maybe |= declared

    def _branches(self, *branches: Sequence[ast.AST], sure: bool) -> None:
        """Only one of `branches` runs (or, if not `sure`, none of them)."""
        before = set(self.names.binds)
        after: list[set[str]] = []
        for branch in branches:
            self.names.binds = set(before)
            self._all(branch)
            after.append(self.names.binds)
        common = set.intersection(*after) if sure and after else before
        self.names.maybe |= set().union(*after) - common
        self.names.binds = common

    def visit_Name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            self._bind(node.id)
        elif node.id not in self.names.binds:
            self.names.now.add(node.id)

    def _change(self, target: ast.expr) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self._change(item)
        elif not isinstance(target, ast.Name) and (root := _root(target)) is not None:
            self.names.changes.add(root)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._all([node.value, *node.targets])
        for target in node.targets:
            self._change(target)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self.visit(ast.Name(node.target.id, ast.Load()))
        self._all([node.value, node.target])
        self._change(node.target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._later([node.annotation])
        if node.value is not None:
            self._all([node.value, node.target])
            self._change(node.target)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            self.visit(target)
            self._change(target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._all([node.value, node.target])

    def visit_Expr(self, node: ast.Expr) -> None:
        self.visit(node.value)
        match node.value:
            case ast.Call(func=ast.Name(id=name)) if name in _SHOWING:
                pass
            case ast.Call(func=func, args=args, keywords=keywords):
                roots = map(_root, [func, *args, *(kw.value for kw in keywords)])
                self.names.passed.update(root for root in roots if root is not None)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        match node:
            case ast.Call(func=ast.Attribute(value=changed, attr=attr)):
                changes = attr in _CHANGING_METHODS
            case ast.Call(func=ast.Name(id=name), args=[changed, *_]):
                changes = name in _CHANGING_FUNCTIONS
            case _:
                return
        if changes and (root := _root(changed)) is not None:
            self.names.changes.add(root)

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self._branches([node.target, *node.body], sure=False)  # perhaps there is nothing in it
        self._branches(node.orelse, sure=False)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        self.visit(node.test)
        self._branches([*node.body, *node.orelse], sure=False)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self._branches(node.body, node.orelse, sure=True)

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        self._branches([*node.body, *node.orelse], *([h] for h in node.handlers), sure=True)
        self._all(node.finalbody)

    visit_TryStar = visit_Try

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._all([node.type])
        if node.name:
            self._bind(node.name)
        self._all(node.body)

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        self._branches(*([case] for case in node.cases), sure=False)

    def visit_MatchAs(self, node: ast.MatchAs | ast.MatchStar) -> None:
        self.generic_visit(node)
        if node.name:
            self._bind(node.name)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self.generic_visit(node)
        if node.rest:
            self._bind(node.rest)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._later([node.value])
        self.visit(node.name)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self.names.star = True
            elif isinstance(node, ast.Import) and "." in alias.name and not alias.asname:
                self.names.maybe.add(alias.name.split(".")[0])  # `import a.b`, `import a.c`
            else:
                self._bind(alias.asname or alias.name)

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._all(node.decorator_list)
        params = self._signature(node.args)
        self._later([node.returns])
        self._later(node.body, params)
        self._bind(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._later([node.body], self._signature(node.args))

    def _signature(self, args: ast.arguments) -> set[str]:
        self._all([*args.defaults, *args.kw_defaults])
        every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
        params = [a for a in every if a is not None]
        self._later([a.annotation for a in params])
        return {a.arg for a in params}

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._all([*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)])
        inner = Names(binds=set(self.names.binds))
        _Visitor(inner)._all(node.body)
        self.names.now |= inner.now
        self.names.later |= inner.later
        self._bind(node.name)

    def _comprehension(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        outer = self.names.binds
        self.names.binds = set(outer)
        for gen in node.generators:
            self._all([gen.iter, gen.target, *gen.ifs])
        if isinstance(node, ast.DictComp):
            self._all([node.key, node.value])
        else:
            self.visit(node.elt)
        walrus = {n.target.id for n in ast.walk(node) if isinstance(n, ast.NamedExpr)}
        self.names.binds = outer | walrus

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension


@dataclass(slots=True, eq=False)
class Definition:
    """One top-level statement (of an import: one of its names)."""

    stmt: ast.stmt
    names: Names
    source: str
    of_table: bool
    """It reads or makes a table, so no other step can repeat it."""
    used: bool = False
    """A step has it in its code."""
    by_op: bool = False
    """An op's code, which does not change the values it gets."""
    objects: dict[str, int] = field(default_factory=dict)
    """A number for the object behind each name it binds (`a = b`: the same one)."""
    changed: set[int] = field(default_factory=set)
    """The numbers of the objects it changes."""

    @property
    def is_import(self) -> bool:
        return isinstance(self.stmt, _IMPORTS)

    @property
    def runs_code(self) -> bool:
        """Whether it calls something, which may do more than define a name."""
        return _calls(self.stmt)


@dataclass(slots=True)
class Needed:
    """What some code takes from the statements before it."""

    definitions: list[Definition] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    """Tables that functions among them read."""
    of_table: bool = False
    """It also needs a value taken from a table."""
    unknown: bool = False
    """It also needs a name that nothing defines."""
    lost: set[str] = field(default_factory=set)
    """Names whose value no other step can have: they are tables now, or a step with a table
    changed them (`df["n"] = numbers.pop()`)."""

    @property
    def code(self) -> list[str]:
        """Their source, in the order of the script."""
        parts: list[str] = []
        group: ast.ImportFrom | None = None  # `from a import b, c`: on one line again
        for item in self.definitions:
            stmt = item.stmt
            if (
                isinstance(stmt, ast.ImportFrom)
                and group is not None
                and (stmt.module, stmt.level, stmt.lineno)
                == (group.module, group.level, group.lineno)
            ):
                group.names += stmt.names
                parts[-1] = ast.unparse(group)
                continue
            group = copy.deepcopy(stmt) if isinstance(stmt, ast.ImportFrom) else None
            parts.append(item.source)
        return parts


class Definitions:
    """The statements of a script so far, in order."""

    def __init__(self, given: Collection[str]) -> None:
        self.items: list[Definition] = []
        self._objects: dict[str, int] = {}
        self._given = given
        """Imports that all code has without asking."""

    def add(self, stmt: ast.stmt, source: str, *, of_table: bool, by_op: bool = False) -> None:
        if not isinstance(stmt, _IMPORTS):
            self._append(Definition(stmt, names_of([stmt]), source, of_table, by_op=by_op))
            return
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            return  # annotations are lazy since Python 3.14
        for alias in stmt.names:
            single = copy.copy(stmt)
            single.names = [alias]
            self._append(Definition(single, names_of([single]), ast.unparse(single), of_table))

    def mark(self) -> tuple[int, dict[str, int]]:
        """The state to go `back` to."""
        return len(self.items), dict(self._objects)

    def back(self, mark: tuple[int, dict[str, int]]) -> None:
        """Forget the statements since `mark`."""
        n, self._objects = mark
        del self.items[n:]

    def _append(self, item: Definition) -> None:
        changes = item.names.changes | (set() if item.of_table else item.names.passed)
        item.changed = {self._objects[n] for n in changes if n in self._objects}
        match item.stmt:
            case ast.Assign(value=ast.Name(id=other)) if other in self._objects:
                same = self._objects[other]
            case _:
                same = None
        for name in item.names.binds | item.names.maybe:
            number = same if same is not None else len(self.items) + 1
            item.objects[name] = self._objects[name] = number
        self.items.append(item)

    def unused(self) -> list[Definition]:
        """Those that call something, and neither a step nor another one of them has it."""
        result = []
        for i, item in reversed(list(enumerate(self.items))):
            if item.runs_code and not item.of_table and not item.used:
                result.append(item)
                for other in self.needed(item.names, (), before=i).definitions:
                    other.used = True
        return result

    def needed(
        self,
        names: Names,
        tables: Collection[str],
        *,
        calls: bool = True,
        before: int | None = None,
    ) -> Needed:
        """The statements that code with these `names` needs of those so far (or `before` one).

        `tables`: the names of tables now. `calls`: the code may call its own functions.
        """
        end = len(self.items) if before is None else before
        wanted = names.now | names.later if calls else names.now
        perhaps = names.binds | names.maybe
        todo = [(name, end) for name in sorted(wanted)]
        seen: set[tuple[str, int]] = set()
        found: set[int] = set()
        result = Needed()
        while todo:
            name, stop = entry = todo.pop()
            if entry in seen:
                continue
            seen.add(entry)
            if name in tables:
                if stop == end:
                    result.tables.append(name)
                elif self._definitions_of(name, stop)[1]:
                    result.lost.add(name)
                continue
            known, indexes = self._definitions_of(name, stop)
            result.unknown |= not known and name not in _BUILTINS | {"pd", "np"} | perhaps
            for i in indexes:
                item = self.items[i]
                binds = item.names.binds
                if not isinstance(item.stmt, (*_FUNCTIONS, ast.ClassDef)):
                    binds = binds | item.names.maybe
                if item.of_table or binds & set(tables):
                    result.of_table = True
                    if name not in item.names.binds | item.names.maybe:
                        result.lost.add(name)
                    break
                if i not in found:
                    found.add(i)
                    perhaps |= item.names.maybe
                    todo += [(n, i) for n in item.names.now]
                    todo += [(n, end) for n in item.names.later]
        if result.unknown and (stars := {i for i, t in enumerate(self.items) if t.names.star}):
            found |= stars
            result.unknown = False
        result.definitions = [self.items[i] for i in sorted(found)]
        result.tables = sorted({*result.tables} - (names.now | names.later))
        return result

    def _definitions_of(self, name: str, stop: int) -> tuple[bool, list[int]]:
        """Whether `name` is known before statement `stop`, and what makes its value."""
        indexes: list[int] = []
        for i in reversed(range(stop)):
            item = self.items[i]
            if name in item.names.binds | item.names.maybe:
                if item.is_import and item.source in self._given:
                    return True, []
                indexes.append(i)
                if name in item.names.binds:
                    break
        if not indexes:
            return False, []
        if self.items[indexes[0]].is_import:  # `np.random.seed(1)` does not change `np`
            once = {self.items[i].source: i for i in indexes if self.items[i].is_import}
            return True, list(once.values())
        thing = self.items[indexes[0]].objects[name]
        changes = [i for i in range(stop) if thing in self.items[i].changed]
        return True, sorted({*indexes, *changes}, reverse=True)

    def defines(self, stmt: ast.stmt, tables: Collection[str]) -> bool:
        """Whether `stmt` only defines names for later code, without a table."""
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            return True  # a docstring
        if isinstance(stmt, (*_IMPORTS, *_FUNCTIONS, ast.ClassDef)):
            return not names_of([stmt]).binds & set(tables)
        names = names_of([stmt])
        calls = not (isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Lambda))
        needed = self.needed(names, tables, calls=calls)
        reads = names.now | (names.later if calls else set())
        if needed.of_table or needed.tables or reads & set(tables):
            return False
        bound = names.binds | names.maybe
        if bound:
            return not bound & set(tables)
        return any(self._is_value(name) for name in names.changes | names.passed)

    def _is_value(self, name: str) -> bool:
        """Whether an earlier statement made `name`, other than an import."""
        _known, indexes = self._definitions_of(name, len(self.items))
        return bool(indexes) and not self.items[indexes[0]].is_import

    def constant(self, name: str) -> ast.expr | None:
        """The literal that `name` stands for (`PATH = "a.csv"`), if nothing can have changed it."""
        _known, indexes = self._definitions_of(name, len(self.items))
        if len(indexes) != 1:
            return None
        stmt = self.items[indexes[0]].stmt
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            return None
        try:
            value = ast.literal_eval(stmt.value)
        except ValueError:
            return None
        if isinstance(value, (list, dict, set)) and any(
            name in item.names.now | item.names.later and not item.by_op
            for item in self.items[indexes[0] + 1 :]
        ):
            return None  # e.g. `other = names`, `extend(names)`
        return stmt.value

    def with_constants(self, stmt: ast.stmt, tables: Collection[str]) -> ast.stmt | None:
        """`stmt` with the constants it uses written out. None: it uses none."""
        nested = {n.arg for n in ast.walk(stmt) if isinstance(n, ast.arg)} | {
            n.id
            for n in ast.walk(stmt)
            if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)
        }
        names = names_of([stmt])
        values = {
            name: value
            for name in (names.now | names.later) - set(tables) - nested
            if (value := self.constant(name)) is not None
        }
        return _WriteOut(values).visit(copy.deepcopy(stmt)) if values else None


class _WriteOut(ast.NodeTransformer):
    """Puts literals in place of names, also into f-strings and texts put together with `+`."""

    def __init__(self, values: dict[str, ast.expr]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.expr:
        value = self.values.get(node.id)
        return node if value is None else ast.copy_location(copy.deepcopy(value), node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.expr:
        parts: list[str] = []
        for value in node.values:
            match self.visit(value):
                case ast.Constant(value=str() as text):
                    parts.append(text)
                case ast.FormattedValue(
                    value=ast.Constant(value=str() | int() as item), conversion=-1, format_spec=None
                ):
                    parts.append(str(item))
                case _:
                    return node
        return ast.copy_location(ast.Constant("".join(parts)), node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        self.generic_visit(node)
        match node:
            case ast.BinOp(ast.Constant(str() as left), ast.Add(), ast.Constant(str() as right)):
                return ast.copy_location(ast.Constant(left + right), node)
        return node
