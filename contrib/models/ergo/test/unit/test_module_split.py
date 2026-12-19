# SPDX-License-Identifier: Apache-2.0
"""The split of ``model.py`` into ``attention.py``, ``fp8_kv_write.py`` and ``dcp_rows.py`` keeps its promises.

Four checks, about a second each, no model build:

 1. ``model`` still exports the moved functions and classes, as the same objects (tests, tools and other modules
    import them from ``ergo_neuron.model``);
 2. the switch constants of ``attention.py`` (every top-level assignment there), ``FP8_CLAMP_MAX`` and the three
    helpers a test replaces are NOT attributes of ``model``: a test that still sets one on ``model`` fails with
    AttributeError instead of changing nothing, because ``ErgoAttention`` reads the name in ``attention``;
 3. the three new modules do not import ``model`` at the top (no cycle: ``model`` imports them);
 4. each of them imports on its own in a fresh interpreter, and importing ``attention`` does not load ``model``;
 5. no test or tool sets or assigns a moved name on the ``model`` module (``monkeypatch.setattr(M, "_X", ...)``
    or ``M._X = ...``, on one line or several): the moved code reads the name in its own module, so such a patch
    is silent (the first run after the split found one: ``dcp_row_chunks`` in test_dspark_verify_rows.py).

``test_a_planted_*`` run checks 2, 3 and 5 against a planted fault to show that they can fail.
"""

import ast
import os
import pathlib
import subprocess
import sys
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest

import ergo_neuron.attention as attention
import ergo_neuron.dcp_rows as dcp_rows
import ergo_neuron.fp8_kv_write as fp8_kv_write
import ergo_neuron.model as model

SRC = pathlib.Path(model.__file__).resolve().parent
NEW_MODULES = ("attention", "fp8_kv_write", "dcp_rows")

# Exported again by model.py (same object): the functions and classes that moved.
RE_EXPORTED = {
    attention: ("ErgoAttention", "verify_attn_mode", "_rope_perm"),
    dcp_rows: ("dcp_rows_per_kernel_call", "dcp_row_chunks", "_kernel_call_fits_one_tile", "_dcp_row_state"),
    fp8_kv_write: (
        "_widen_block_table_for_packed_fp8",
        "_write_packed_k",
        "_write_packed_k_bytes",
        "_write_packed_k_bytes_one_pass",
        "_write_packed_k_bytes_one_pass_hoisted",
        "_write_packed_k_words",
        "_merge_packed_k_slots",
    ),
}
# Moved, and replaced by tests: they must be patched where ErgoAttention calls them.
NOT_RE_EXPORTED = ("FP8_CLAMP_MAX", "_clamp_rows_narrow", "_decode_write_index", "_write_packed_k_bytes_lane_scatter")


def top_level_assigned(path: pathlib.Path) -> list[str]:
    names = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            names += [t.id for t in node.targets if isinstance(t, ast.Name)]
    return [n for n in names if n != "logger"]


def constants_missing_from_model_check(model_like, constants) -> list[str]:
    """The names of ``constants`` that ``model_like`` (wrongly) has as attributes."""
    return [n for n in constants if hasattr(model_like, n)]


def top_level_model_imports(source: str) -> list[str]:
    """Top-level import statements of ``source`` that bring in the model module."""
    bad = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if (node.level and mod == "model") or mod.endswith(".model") or mod == "ergo_neuron.model":
                bad.append(f"from {'.' * node.level}{mod} import ...")
            elif not mod and any(a.name == "model" for a in node.names):
                bad.append("from . import model")
        elif isinstance(node, ast.Import):
            bad += [f"import {a.name}" for a in node.names if a.name.endswith(".model")]
    return bad


# --- check 1 -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("module,name", [(m, n) for m, names in RE_EXPORTED.items() for n in names])
def test_model_exports_the_moved_name_as_the_same_object(module, name):
    assert getattr(model, name) is getattr(module, name)


# --- check 2 -----------------------------------------------------------------------------------------------------

def test_the_switch_constants_of_attention_are_not_on_model():
    consts = top_level_assigned(SRC / "attention.py")
    assert "_FP8_DECODE_CLAMP" in consts and "_DIAG_SKIP_KV_WRITE" in consts  # the scan found the constants
    wrong = constants_missing_from_model_check(model, consts + list(NOT_RE_EXPORTED))
    assert not wrong, (
        f"model has {wrong}: a test that sets them on model would change nothing, because ErgoAttention reads "
        "them in ergo_neuron.attention. Patch the attribute of attention."
    )


def test_a_planted_re_export_of_a_constant_is_found():
    planted = types.SimpleNamespace(_FP8_DECODE_CLAMP=True)
    consts = top_level_assigned(SRC / "attention.py")
    assert constants_missing_from_model_check(planted, consts) == ["_FP8_DECODE_CLAMP"]


# --- check 3 -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", NEW_MODULES)
def test_the_new_module_does_not_import_model_at_the_top(name):
    source = (SRC / f"{name}.py").read_text(encoding="utf-8")
    assert top_level_model_imports(source) == []


@pytest.mark.parametrize(
    "line", ["from .model import ErgoDecoderLayer", "from . import model", "import ergo_neuron.model as m",
             "from ergo_neuron.model import ErgoDecoderLayer"]
)
def test_a_planted_top_level_import_of_model_is_found(line):
    assert top_level_model_imports("import os\n" + line + "\n") != []
    assert top_level_model_imports("def f():\n    " + line + "\n") == []  # inside a function it is not at the top


# --- check 4 -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", NEW_MODULES)
def test_the_new_module_imports_alone(name):
    code = (
        f"import sys, ergo_neuron.{name}; "
        f"print('model_loaded=%s' % ('ergo_neuron.model' in sys.modules))"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    assert run.returncode == 0, run.stderr[-2000:]
    assert "model_loaded=False" in run.stdout, run.stdout + run.stderr[-500:]


# --- check 5 -----------------------------------------------------------------------------------------------------

def moved_names() -> set[str]:
    """Every name defined at the top of the three new modules (functions, classes, assignments)."""
    names = set()
    for name in NEW_MODULES:
        for node in ast.parse((SRC / f"{name}.py").read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names - {"logger"}


def model_aliases(tree: ast.AST) -> set[str]:
    aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(
                a.asname for a in node.names
                if a.asname and a.name in ("ergo_neuron.model", "contrib.models.ergo.src.model")
            )
        elif isinstance(node, ast.ImportFrom) and node.module in ("ergo_neuron", "contrib.models.ergo.src"):
            aliases.update((a.asname or a.name) for a in node.names if a.name == "model")
    return aliases


def patches_of_model(source: str, moved: set[str]) -> list[str]:
    """``setattr(<alias of ergo_neuron.model>, "<moved name>", ...)`` and ``<alias>.<moved name> = ...`` in ``source``."""
    tree = ast.parse(source)
    aliases = model_aliases(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("setattr", "delattr"):
            args = node.args
            if len(args) >= 2 and isinstance(args[0], ast.Name) and args[0].id in aliases:
                if isinstance(args[1], ast.Constant) and args[1].value in moved:
                    found.append(f"line {node.lineno}: {node.func.attr}({args[0].id}, {args[1].value!r})")
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        for t in targets:
            for sub in ast.walk(t):
                if (
                    isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                    and sub.value.id in aliases and sub.attr in moved
                ):
                    found.append(f"line {node.lineno}: {sub.value.id}.{sub.attr} = ...")
    return found


def test_no_test_or_tool_patches_a_moved_name_on_model():
    root = SRC.parents[3]
    files = list((root / "contrib/models/ergo/test").rglob("*.py"))
    files += list((root / "contrib/models/ergo/tools").rglob("*.py")) + list((root / "test").rglob("*.py"))
    moved = moved_names()
    assert "_FP8_DECODE_CLAMP" in moved and "dcp_row_chunks" in moved and "ErgoAttention" in moved
    bad = {}
    for f in files:
        found = patches_of_model(f.read_text(encoding="utf-8"), moved)
        if found:
            bad[str(f.relative_to(root))] = found
    assert not bad, f"set on ergo_neuron.model, but the code that reads them is in a new module: {bad}"


PLANTED = [
    "import ergo_neuron.model as M\ndef t(monkeypatch):\n    monkeypatch.setattr(M, '_FP8_DECODE_CLAMP', True)\n",
    "import ergo_neuron.model as ergo_model\ndef t(monkeypatch):\n    monkeypatch.setattr(\n        ergo_model, 'dcp_row_chunks',\n        lambda *a: [1],\n    )\n",
    "from ergo_neuron import model as em\nem._FP8_PREFILL_BF16 = True\n",
]


@pytest.mark.parametrize("source", PLANTED)
def test_a_planted_patch_of_a_moved_name_on_model_is_found(source):
    assert len(patches_of_model(source, moved_names())) == 1


def test_a_patch_of_a_name_model_keeps_is_not_flagged():
    source = (
        "import ergo_neuron.model as M\ndef t(monkeypatch):\n"
        "    monkeypatch.setattr(M, '_PREFILL_SPLIT_REDUCE', True)\n    monkeypatch.setattr(M, 'get_tp_group', None)\n"
    )
    assert patches_of_model(source, moved_names()) == []
