"""Nothing reaches across the underscore boundary into ``modalens`` (#436).

Copilot flagged this independently on two different PRs, which is what makes it a rule
rather than two point fixes: a driver that calls a private helper is coupled to internals
nobody promised to keep, so a refactor inside ``modalens`` breaks an external script with no
signal at the boundary. Both original cases had a real reason to want the behaviour -- one
needed byte-identical prompt rendering -- and in both the answer was to promote the helper to
a public name, not to keep reaching.

The analysis is provenance-aware rather than name-matching. A bare "is this attribute name
private and also defined somewhere in modalens" test flags ``third_party()._flush()`` the
moment modalens happens to define its own ``_flush``, which is a false positive about code
that never touches this package. So receivers are traced back to a modalens binding -- an
import, a call on one, or a parameter annotated with one -- and only those are judged. A
module-private helper used inside its own file is fine and is never flagged.

Entries are keyed by (file, symbol) and deliberately carry no line number. They used to,
on the reasoning that moving a crossing should count as touching it. #454's repo-wide ruff
reformat then shifted twelve imports by a few lines each and broke all thirty entries at
once -- reported simultaneously as new crossings and as stale ones, for code where not a
single crossing had changed. A line number is incidental to the invariant this gate states,
which is that a given file reaches for a given private name.

This is a ratchet, not a cleanup. The rule turned up far more crossings than the two Copilot
found, and refactoring all of them at once is a bigger change than #436 asks for, so the
existing ones are listed in ``tests/private_boundary_baseline.txt``. The list may only
shrink, and that is enforced two ways: a new crossing fails, and the entry count is capped by
``max-entries`` in the baseline header, so adding a line to launder a new crossing fails too.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "modalens"
CALLERS = [ROOT / "scripts", PACKAGE]
BASELINE = Path(__file__).parent / "private_boundary_baseline.txt"
MAX_ENTRIES = re.compile(r"^#\s*max-entries:\s*(\d+)\s*$", re.MULTILINE)


def _is_private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def _owned_privates() -> dict[str, Path]:
    """Private functions, methods and module-level constants defined in the package.

    Constants matter as much as functions: ``_OPTION_KEYS`` is exactly the kind of internal
    a driver reaches for, and a function-only scan misses it entirely.
    """
    owned: dict[str, Path] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_private(node.name):
                owned.setdefault(node.name, path)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and _is_private(target.id):
                        owned.setdefault(target.id, path)
            elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                    and _is_private(node.target.id)):
                owned.setdefault(node.target.id, path)
    return owned


def _root_name(node: ast.AST) -> str | None:
    """The leftmost identifier of an attribute chain, e.g. ``a`` in ``a.b.c``."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _modalens_bindings(tree: ast.AST) -> set[str]:
    """Names in this module that refer to something from ``modalens``.

    Imports seed the set; a call on one of them propagates (``lens = MedGemmaLogitLens(...)``),
    and so does a parameter annotated with one (``def f(renderer: MedGemmaLogitLens)``). That
    is what makes ``renderer._inputs(...)`` attributable to this package rather than to
    whatever else happens to be in scope.
    """
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("modalens"):
            bound.update(alias.asname or alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("modalens"):
                    bound.add(alias.asname or alias.name.split(".")[0])
    # propagate through assignments and annotations until it stops growing
    for _ in range(4):
        before = len(bound)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                src = node.value.func if isinstance(node.value, ast.Call) else node.value
                if _root_name(src) in bound:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            bound.add(target.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in [*node.args.args, *node.args.posonlyargs, *node.args.kwonlyargs]:
                    if arg.annotation is not None and _root_name(arg.annotation) in bound:
                        bound.add(arg.arg)
        if len(bound) == before:
            break
    return bound


def _locally_defined(tree: ast.AST) -> set[str]:
    """Private names this file defines itself, which it is entitled to use."""
    local: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_private(node.name):
            local.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and _is_private(target.id):
                    local.add(target.id)
    return local


def _crossings(path: Path, owned: dict[str, Path]) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(ROOT).as_posix()      # posix so the baseline is platform-stable
    bound = _modalens_bindings(tree)
    local = _locally_defined(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("modalens"):
            for alias in node.names:
                if _is_private(alias.name):
                    found.append(f"{rel} imports {alias.name}")
        elif isinstance(node, ast.Attribute) and _is_private(node.attr):
            if node.attr not in owned or owned[node.attr] == path or node.attr in local:
                continue
            if _root_name(node.value) in bound:   # provenance: a modalens object, not any object
                found.append(f"{rel} reaches .{node.attr}")
    return found


def all_crossings() -> set[str]:
    owned = _owned_privates()
    found: set[str] = set()
    for root in CALLERS:
        for path in sorted(root.rglob("*.py")):
            found.update(_crossings(path, owned))
    return found


def _baseline() -> tuple[set[str], int | None]:
    if not BASELINE.is_file():
        return set(), None
    text = BASELINE.read_text(encoding="utf-8")
    cap = MAX_ENTRIES.search(text)
    entries = {line.strip() for line in text.splitlines()
               if line.strip() and not line.startswith("#")}
    return entries, int(cap.group(1)) if cap else None


def test_no_new_caller_reaches_into_a_private_package_helper():
    entries, _ = _baseline()
    new = sorted(all_crossings() - entries)
    assert not new, (
        "these call sites reach across the underscore boundary into modalens:\n  "
        + "\n  ".join(new)
        + "\n\nPromote the helper to a public name (or add a thin public wrapper) instead. "
          "Do not add it to the baseline; that list is only allowed to shrink. See #436."
    )


def test_the_baseline_only_shrinks():
    """A fixed or moved crossing has to leave the list, and the list may never grow."""
    entries, cap = _baseline()
    assert cap is not None, "the baseline must declare `# max-entries: N` so growth can fail"
    assert len(entries) <= cap, (
        f"the baseline has {len(entries)} entries against a cap of {cap}. Growing it launders "
        "a new crossing past the gate; fix the crossing instead. Lower the cap when entries "
        "are removed."
    )
    stale = sorted(entries - all_crossings())
    assert not stale, (
        "these baseline entries no longer describe a real crossing, so delist them (and lower "
        "`max-entries` to match):\n  " + "\n  ".join(stale)
        + "\n\n(A line number change counts: the entry names a call site, not a file.)"
    )


def test_the_gate_does_not_flag_a_third_party_private_of_the_same_name(tmp_path):
    """The false positive maximinl found: a same-named private on an unrelated object."""
    owned = {"_flush": PACKAGE / "cache.py"}
    sample = tmp_path / "sample.py"
    sample.write_text("import third_party\nthird_party.Client()._flush()\n", encoding="utf-8")
    # relative_to(ROOT) needs the file under the repo, so point the analysis at a real path
    target = ROOT / "tests" / "_boundary_probe.py"
    target.write_text(sample.read_text(encoding="utf-8"), encoding="utf-8")
    try:
        assert _crossings(target, owned) == []
    finally:
        target.unlink()


def test_the_gate_still_flags_a_real_modalens_receiver():
    owned = {"_inputs": PACKAGE / "render.py"}
    target = ROOT / "tests" / "_boundary_probe.py"
    target.write_text(
        "from modalens.render import MedGemmaLogitLens\n"
        "lens = MedGemmaLogitLens()\n"
        "lens._inputs(pair, cond)\n", encoding="utf-8")
    try:
        assert _crossings(target, owned) == ["tests/_boundary_probe.py reaches ._inputs"]
    finally:
        target.unlink()


def test_module_private_constants_count_as_owned():
    """`_OPTION_KEYS` is exactly what a driver reaches for; a function-only scan misses it."""
    owned = _owned_privates()
    assert "_OPTION_KEYS" in owned
