"""Mission E increment 0: every third-party import must be declared.

The AST walk covers ``audio_whisper/`` plus ``tools/`` and ``scripts/`` when
they exist.  Imports are filtered with ``sys.stdlib_module_names``; the module
name is mapped to a distribution name and checked against every
``requirements*.txt`` file and the ``pyproject.toml`` dependencies/extras.

``missing_declared`` is a pure helper (no filesystem access) so the negative
case can be proven on a synthetic requirements string: a requirements text
without ``requests`` must fail an import set that uses ``requests``.
"""
from __future__ import annotations

import ast
import re
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
AUDIO_WHISPER = REPO / "audio_whisper"

# Imports that only ever run inside ``try/except`` blocks which already raise a
# friendly "install X" message and degrade gracefully at runtime.  They are
# optional heavy backends, not app requirements: the app runs without them and
# reports the missing backend.  Keep this list explicit and documented; a
# guarded import that the app *requires* (like ``requests``) must never be
# listed here and must be declared in requirements.txt instead.
ALLOWED_OPTIONAL_GUARDED = frozenset(
    {
        "df",           # DeepFilterNet denoiser, OFF by default, friendly error
        "librosa",      # used only inside the guarded denoiser path above
        "datasets",     # scripts/benchmark.py optional HF download path
        "soundfile",    # scripts/benchmark.py optional FLEURS download path
        "keyring",      # optional credential store, guarded in engines.py
        "ctranslate2",  # optional GPU-backend capability check; pulled in
                        # transitively by faster-whisper
    }
)

_ALIAS = {
    "faster_whisper": "faster-whisper",
    "pyaudiowpatch": "pyaudiowpatch",
}


def iter_source_files():
    yield from sorted(AUDIO_WHISPER.rglob("*.py"))
    for extra in ("tools", "scripts"):
        folder = REPO / extra
        if folder.is_dir():
            yield from sorted(folder.rglob("*.py"))


def _in_try_block(module_node: ast.Try, stmt: ast.stmt) -> bool:
    for item in ast.walk(module_node):
        if isinstance(item, ast.Try):
            for body in (item.body, item.handlers, item.orelse):
                if stmt in body or any(s is stmt for s in body):
                    return True
    return False


def _walk(node, try_depth=0):
    """Yield (top_level_module, guarded) for every Import/ImportFrom."""
    for stmt in ast.iter_child_nodes(node):
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names = []
            if isinstance(stmt, ast.Import):
                names = [alias.name for alias in stmt.names]
            else:
                if stmt.level:  # relative import inside the package
                    yield from _walk(stmt, try_depth)
                    continue
                if stmt.module:
                    names = [stmt.module]
            for name in names:
                top = name.split(".")[0]
                yield top, try_depth > 0
        elif isinstance(stmt, ast.Try):
            yield from _walk(stmt, try_depth + 1)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield from _walk(stmt, try_depth)
        else:
            yield from _walk(stmt, try_depth)


def collect_imports():
    """Return {module: guarded} for all collected source files."""
    found: dict[str, bool] = {}
    for path in iter_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for module, guarded in _walk(tree):
            found[module] = found.get(module, False) or guarded
    return found


def normalize_dist(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name.strip().lower())


def parse_requirements(text: str) -> set[str]:
    """Distribution names from a requirements-style text."""
    declared = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "-")):
            continue
        name = re.split(r"[<>=!~\[; ]", line, 1)[0].strip()
        if name:
            declared.add(normalize_dist(name))
    return declared


def declared_distributions():
    declared = set()
    for path in sorted(REPO.glob("requirements*.txt")):
        declared |= parse_requirements(path.read_text(encoding="utf-8"))
    pyproject = REPO / "pyproject.toml"
    if pyproject.is_file():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        project = data.get("project", {})
        for dep in project.get("dependencies", []):
            declared |= parse_requirements(dep)
        for deps in (project.get("optional-dependencies") or {}).values():
            for dep in deps:
                declared |= parse_requirements(dep)
    return declared


def module_to_distribution(module: str) -> str:
    return normalize_dist(_ALIAS.get(module, module))


def missing_declared(imports, requirements_text: str) -> set[str]:
    """Pure helper: which third-party imports are NOT declared in the text."""
    declared = parse_requirements(requirements_text)
    stdlib = set(sys.stdlib_module_names)
    missing = set()
    for module in imports:
        top = str(module).split(".")[0]
        if top in stdlib or top in {"audio_whisper", "tools", "scripts"}:
            continue
        if module_to_distribution(top) not in declared:
            missing.add(str(module))
    return missing


def test_requests_is_declared_in_requirements_txt():
    text = (REPO / "requirements.txt").read_text(encoding="utf-8")
    declared = parse_requirements(text)
    assert normalize_dist("requests") in declared


def test_every_third_party_import_is_declared():
    imports = collect_imports()
    declared = declared_distributions()
    stdlib = set(sys.stdlib_module_names)
    missing = []
    for module, guarded in sorted(imports.items()):
        top = module.split(".")[0]
        if top in stdlib or top in {"audio_whisper", "tools", "scripts"}:
            continue
        dist = module_to_distribution(top)
        if dist in declared:
            continue
        if guarded and top in ALLOWED_OPTIONAL_GUARDED:
            continue
        missing.append(f"{module} (guarded={guarded})")
    assert not missing, f"undeclared third-party imports: {missing}"


def test_missing_declared_flags_missing_requests():
    # Negative test on a synthetic requirements string: no `requests` line.
    missing = missing_declared(["requests", "numpy"], "numpy>=1.26,<3\n")
    assert "requests" in missing
    assert "numpy" not in missing


def test_missing_declared_passes_when_declared():
    missing = missing_declared(
        ["requests", "numpy"],
        "numpy>=1.26\nrequests>=2.28\n",
    )
    assert missing == set()
