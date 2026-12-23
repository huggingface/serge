"""Which tests did a patch give new expected values?

The GPU gate proves a code change only for tests whose assertions the patch left
alone. :func:`reviewbot.expectation_guard.classify_patch` answers that for the
whole patch, so two kinds of change kept the "Verified on GPU" claim:

* a mixed patch. transformers#52273 changed how a model loads and also replaced
  its expected text with ``"hello"``, which is the prompt: the model had produced
  40 special tokens that decoding strips;
* a literal converted to ``Expectations({...})``, the shape this repo asks for.
  The added import and ``get_expectation()`` call read as code
  (transformers#47938, #48838, #48882, #49076).

This module compares the test files' syntax trees, so formatting and comments
never count.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterator, Mapping, Optional

from .expectation_guard import is_test_path
from .expectation_keys import changes_outside_blocks

__all__ = ["Rewritten", "is_value_only", "rewritten_expectations"]

_EXPECTED_NAME = re.compile(r"expect", re.IGNORECASE)
# Names that hold model input, and the callables that take it first.
_PROMPT_NAME = re.compile(r"prompt|text|sentence|question|input", re.IGNORECASE)
_ENCODER = re.compile(r"tokenizer|processor|pipe|generator", re.IGNORECASE)
_TOLERANCES = frozenset({"atol", "rtol", "places", "delta", "abs_tol", "rel_tol"})
_SPECIAL_TOKEN = re.compile(r"<[^<>\s]{1,40}>|\[/?[A-Za-z_]{1,20}\]")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass(frozen=True)
class Rewritten:
    """One function, class or module body whose expected values changed."""

    path: str
    scope: str  # "Class::test_name", "Class", or "" for the module body
    # New expected texts that hold nothing but a prompt from the same test.
    prompt_only: tuple[str, ...] = ()

    def covers(self, nodeid: str) -> bool:
        """Whether ``nodeid`` runs against these values. A change outside a test
        function (a class attribute, a shared helper) counts for the whole class
        or file, because any test there may read it."""
        path, _, rest = nodeid.partition("::")
        if path != self.path:
            return False
        name = re.sub(r"\[.*\]$", "", rest)
        owner, _, leaf = self.scope.rpartition("::")
        if leaf.startswith("test"):
            return name == self.scope
        # A class is its own owner; a method or function belongs to its parent.
        owner = owner if leaf[:1].islower() or leaf[:1] == "_" else self.scope
        return not owner or name == owner or name.startswith(owner + "::")


@dataclass
class _Facts:
    values: Counter = field(default_factory=Counter)
    tolerances: Counter = field(default_factory=Counter)
    texts: Counter = field(default_factory=Counter)  # expected generated text
    prompts: set = field(default_factory=set)


def _name(node: ast.AST) -> str:
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def _literals(node: ast.AST) -> Iterator[str]:
    """Source text of each literal under ``node``, with its minus sign."""
    if isinstance(node, ast.Constant) or (
        isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant)
    ):
        yield ast.unparse(node)
        return
    if isinstance(node, ast.Call) and _name(node.func) == "Expectations" and node.args:
        # The keys say where a value applies; only the values are expected.
        block = node.args[0]
        for value in block.values if isinstance(block, ast.Dict) else [block]:
            yield from _literals(value)
        return
    for child in ast.iter_child_nodes(node):
        yield from _literals(child)


def _plain_strings(node: ast.AST) -> Iterator[str]:
    """Strings of a literal string, list or ``Expectations`` block. Anything
    computed (``inputs["input_ids"]``) or keyed yields nothing."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, (ast.List, ast.Tuple)):
        for item in node.elts:
            yield from _plain_strings(item)
    elif isinstance(node, ast.Call) and _name(node.func) == "Expectations":
        if node.args and isinstance(node.args[0], ast.Dict):
            for value in node.args[0].values:
                yield from _plain_strings(value)
    elif isinstance(node, ast.Call) and _name(node.func) == "get_expectation":
        if isinstance(node.func, ast.Attribute):
            yield from _plain_strings(node.func.value)


def _scan(node: ast.AST, facts: _Facts) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _SCOPES):
            continue
        expected: list[ast.AST] = []
        if isinstance(child, ast.Assign):
            if any(_EXPECTED_NAME.search(_name(t)) for t in child.targets):
                expected = [child.value]
                facts.texts.update(_plain_strings(child.value))
            elif any(_PROMPT_NAME.search(_name(t)) for t in child.targets):
                facts.prompts.update(_plain_strings(child.value))
        elif isinstance(child, ast.AnnAssign) and child.value is not None:
            if _EXPECTED_NAME.search(_name(child.target)):
                expected = [child.value]
        elif isinstance(child, ast.Assert):
            expected = [child.test]
        elif isinstance(child, ast.Call):
            for kw in child.keywords:
                if kw.arg in _TOLERANCES:
                    facts.tolerances[f"{kw.arg}={ast.unparse(kw.value)}"] += 1
            if _name(child.func) == "Expectations":
                expected = [child]
            elif _name(child.func).lower().startswith("assert"):
                expected = list(child.args)
            elif child.args and _ENCODER.search(_name(child.func)):
                facts.prompts.update(_plain_strings(child.args[0]))
        if expected:
            for part in expected:
                facts.values.update(_literals(part))
            # Tolerances sit inside the assertion; nothing else there matters.
            for part in ast.walk(child):
                if part is not child and isinstance(part, ast.Call):
                    for kw in part.keywords:
                        if kw.arg in _TOLERANCES:
                            facts.tolerances[f"{kw.arg}={ast.unparse(kw.value)}"] += 1
            continue
        _scan(child, facts)


def _scopes(tree: ast.Module) -> dict[str, _Facts]:
    out: dict[str, _Facts] = {}

    def visit(node: ast.AST, scope: str) -> None:
        facts = out.setdefault(scope, _Facts())
        _scan(node, facts)
        stack = list(ast.iter_child_nodes(node))
        while stack:
            child = stack.pop()
            if isinstance(child, _SCOPES):
                visit(child, f"{scope}::{child.name}" if scope else child.name)
            else:
                stack.extend(ast.iter_child_nodes(child))

    visit(tree, "")
    return out


def _bare(text: str) -> str:
    return " ".join(_SPECIAL_TOKEN.sub(" ", text).split())


def _prompt_only(texts: Counter, prompts: set) -> tuple[str, ...]:
    """Expected texts equal to one of the test's prompts once special tokens are
    gone: the model added nothing a reader could check."""
    bare = {_bare(p) for p in prompts} - {""}
    return tuple(t for t in texts if _bare(t) in bare)


def rewritten_expectations(
    files: Mapping[str, tuple[Optional[str], Optional[str]]],
) -> list[Rewritten]:
    """Every scope that existed before the patch and has new expected values or
    tolerances after it. ``files`` maps a path to its old and new source; a new,
    deleted or unparseable file is skipped. Removing a value is not a rewrite."""
    out: list[Rewritten] = []
    for path, (old_src, new_src) in sorted(files.items()):
        if not is_test_path(path) or not path.endswith(".py"):
            continue
        try:
            old = _scopes(ast.parse(old_src or ""))
            new = _scopes(ast.parse(new_src or ""))
        except (SyntaxError, ValueError):
            continue
        for scope in sorted(old.keys() & new.keys()):
            values = new[scope].values - old[scope].values
            if values or new[scope].tolerances - old[scope].tolerances:
                texts = new[scope].texts - old[scope].texts
                prompt_only = _prompt_only(texts, new[scope].prompts)
                out.append(Rewritten(path, scope, prompt_only))
    return out


def is_value_only(
    files: Mapping[str, tuple[Optional[str], Optional[str]]],
) -> bool:
    """Whether the patch changes ``Expectations`` blocks and nothing else, apart
    from the import and ``get_expectation()`` call a conversion needs."""
    if not files:
        return False
    for path, (old, new) in files.items():
        if not is_test_path(path) or old is None or new is None:
            return False
        if changes_outside_blocks(old, new) != []:
            return False
    return True
