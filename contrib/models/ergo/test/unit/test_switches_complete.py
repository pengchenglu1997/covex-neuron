# SPDX-License-Identifier: Apache-2.0
"""The switch table (ergo_neuron/switches.py) is complete and agrees with the code and the README.

Three checks, a few seconds, no model build:

 1. every ``VLLM_NEURON_*`` name that appears in ``contrib/models/ergo/src`` is a row of the table;
 2. every ``graph`` row, set to its probe value, changes the compile-cache key
    (``build_fingerprint_inputs`` -> ``model_switches``), and none changes it while unset or set to
    its default; every name the key function lists is a ``graph`` row;
 3. every non-``diag`` row has a row in ``contrib/models/ergo/README.md``, under the heading the
    table names.

Each check is a function over its inputs, and a last group of tests runs it against a planted fault
(an unlisted name, a dropped key line, a row under the wrong heading) to show that it can fail.
"""

import inspect
import os
import pathlib
import re
import types

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

import pytest

import ergo_neuron.switches as S
import vllm_neuron.vllm.inductor_cache as IC

SRC = pathlib.Path(S.__file__).resolve().parent
README = SRC.parent / "README.md"
NAME = re.compile(r"VLLM_NEURON_[A-Z0-9]+(?:_[A-Z0-9]+)*")
KINDS = ("graph", "host", "diag")


# --- check 1: names in the source -------------------------------------------------------------------------------

def names_in_source(root: pathlib.Path) -> dict[str, str]:
    """Every VLLM_NEURON_* name found in a .py file under ``root``, with the first file it is in."""
    found: dict[str, str] = {}
    for path in sorted(root.rglob("*.py")):
        if path.name == "switches.py":  # the table itself
            continue
        for name in NAME.findall(path.read_text(encoding="utf-8")):
            found.setdefault(name, path.relative_to(root).as_posix())
    return found


def unlisted(found: dict[str, str], table) -> list[str]:
    return [f"{name} (in {where})" for name, where in sorted(found.items()) if name not in table]


# --- check 2: the compile-cache key -----------------------------------------------------------------------------

def _fingerprint_switches(monkeypatch) -> dict:
    """The ``model_switches`` entry of the compile-cache inputs for the current environment."""
    for attr, value in (
        ("_collect_buckets", {}),
        ("_kv_cache_sizing", {}),
        ("_prefix_match_unit", None),
        ("_platform_target", "trn2"),
        ("_compiler_options", {}),
        ("_versions", {}),
        ("_neff_cache_dir", ""),
    ):
        monkeypatch.setattr(IC, attr, lambda *a, _v=value, **k: _v)
    spec = types.SimpleNamespace(method="dspark", num_speculative_tokens=7)
    config = types.SimpleNamespace(compute_hash=lambda: "h", speculative_config=spec)
    return IC.build_fingerprint_inputs(config, None).get("model_switches", {})


def _clean_env(monkeypatch) -> None:
    for name in S.SWITCHES:
        monkeypatch.delenv(name, raising=False)


def keyed(monkeypatch, name: str, value: str) -> bool:
    """True when setting ``name`` to ``value`` changes the cache key (all other switches unset)."""
    _clean_env(monkeypatch)
    base = _fingerprint_switches(monkeypatch)
    monkeypatch.setenv(name, value)
    return _fingerprint_switches(monkeypatch) != base


def names_in_key_function() -> set[str]:
    text = inspect.getsource(IC._model_graph_switches) + inspect.getsource(IC.build_fingerprint_inputs)
    return set(NAME.findall(text))


# --- check 3: the README rows -----------------------------------------------------------------------------------

def _slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def readme_rows(text: str) -> dict[str, str]:
    """Name -> slug of the heading above the table row whose first cell is `NAME`."""
    rows: dict[str, str] = {}
    heading, fenced = "", False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        elif fenced:
            continue
        elif line.startswith("#"):
            heading = _slug(line.lstrip("#"))
        else:
            m = re.match(r"^\|\s*`(" + NAME.pattern + r")`\s*\|", line)
            if m:
                rows.setdefault(m.group(1), heading)
    return rows


def readme_problems(rows: dict[str, str], table) -> list[str]:
    problems = []
    for name, row in table.items():
        if row.kind == "diag" and name not in rows:
            continue
        if name not in rows:
            problems.append(f"{name}: no row in README.md (expected under #{row.anchor})")
        elif rows[name] != row.anchor:
            problems.append(f"{name}: README row is under #{rows[name]}, the table says #{row.anchor}")
    return problems


# --- the checks on the real tree --------------------------------------------------------------------------------

def test_every_name_in_src_is_in_the_table():
    assert unlisted(names_in_source(SRC), S.SWITCHES) == []


def test_table_rows_are_well_formed():
    for name, row in S.SWITCHES.items():
        assert NAME.fullmatch(name), name
        assert row.kind in KINDS, name
        assert row.default and row.anchor and row.read_in, name
        if row.kind == "graph":
            assert row.probe and row.probe != row.default, f"{name}: a graph row needs a probe other than its default"
        else:
            assert not row.probe, name
    for name in ("VLLM_NEURON_ERGO_EXPERT_FP8", "VLLM_NEURON_ERGO_DIAG_SKIP_KV_WRITE",
                 "VLLM_NEURON_ERGO_NUM_LAYERS", "VLLM_NEURON_ERGO_LAST_LAYER_ATTN_ONLY"):
        assert S.SWITCHES[name].evidence, f"{name}: the kind needs its evidence written down"


def test_unset_switches_leave_the_key_empty(monkeypatch):
    _clean_env(monkeypatch)
    assert _fingerprint_switches(monkeypatch) == {}


@pytest.mark.parametrize("name", S.graph_names())
def test_graph_switch_changes_the_key(monkeypatch, name):
    assert keyed(monkeypatch, name, S.SWITCHES[name].probe), (
        f"{name}={S.SWITCHES[name].probe!r} does not change the compile-cache key: add its line to "
        "_model_graph_switches() in vllm_neuron/vllm/inductor_cache.py (keyed only off the default)"
    )


@pytest.mark.parametrize("name", [n for n in S.graph_names() if S.SWITCHES[n].default != "unset"])
def test_graph_switch_at_its_default_keeps_the_key(monkeypatch, name):
    assert not keyed(monkeypatch, name, S.SWITCHES[name].default), (
        f"{name} set to its default {S.SWITCHES[name].default!r} changes the key: default cache names must not move"
    )


@pytest.mark.parametrize("name", [n for n, r in S.SWITCHES.items() if r.kind != "graph"])
def test_other_switches_do_not_change_the_key(monkeypatch, name):
    # a host or diag switch is not in the key, so its table row does not hide a graph switch
    assert not keyed(monkeypatch, name, "1"), f"{name} is kind {S.SWITCHES[name].kind} but changes the key"


def test_every_name_the_key_lists_is_a_graph_row():
    listed = names_in_key_function()
    assert listed, "the key function lists no name: the scan is broken"
    bad = [n for n in sorted(listed) if n not in S.SWITCHES or S.SWITCHES[n].kind != "graph"]
    assert bad == [], f"listed in the compile-cache key but not a graph row of the table: {bad}"


def test_every_non_diag_switch_has_a_readme_row():
    assert readme_problems(readme_rows(README.read_text(encoding="utf-8")), S.SWITCHES) == []


# --- the checks can fail (planted faults) -----------------------------------------------------------------------

def test_planted_unlisted_name_is_found(tmp_path):
    (tmp_path / "m.py").write_text('import os\nX = os.environ.get("VLLM_NEURON_ERGO_NEW_SWITCH", "0")\n')
    assert unlisted(names_in_source(tmp_path), S.SWITCHES) == ["VLLM_NEURON_ERGO_NEW_SWITCH (in m.py)"]


@pytest.mark.parametrize("name", ["VLLM_NEURON_ERGO_OPROJ_FP32_OUT", "VLLM_NEURON_ERGO_EXPERT_FP8"])
def test_planted_missing_key_line_is_found(monkeypatch, name):
    real = IC._model_graph_switches
    monkeypatch.setattr(IC, "_model_graph_switches", lambda: {k: v for k, v in real().items() if k != name})
    assert not keyed(monkeypatch, name, S.SWITCHES[name].probe)


def test_planted_missing_and_misplaced_readme_rows_are_found():
    rows = readme_rows(README.read_text(encoding="utf-8"))
    name = "VLLM_NEURON_ERGO_OPROJ_FP32_OUT"
    assert name in rows
    anchor = S.SWITCHES[name].anchor
    assert readme_problems({k: v for k, v in rows.items() if k != name}, S.SWITCHES) == [
        f"{name}: no row in README.md (expected under #{anchor})"
    ]
    moved = dict(rows, **{name: "somewhere-else"})
    assert readme_problems(moved, S.SWITCHES) == [
        f"{name}: README row is under #somewhere-else, the table says #{anchor}"
    ]


def test_readme_scan_ignores_code_fences():
    text = "## A\n```\n# not a heading\n| `VLLM_NEURON_ERGO_X` | 0 |\n```\n## B\n| `VLLM_NEURON_ERGO_Y` | 0 |\n"
    assert readme_rows(text) == {"VLLM_NEURON_ERGO_Y": "b"}
