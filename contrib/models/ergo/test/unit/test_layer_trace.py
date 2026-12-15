# SPDX-License-Identifier: Apache-2.0
"""The layer trace: truncated-model sweeps, the stage switch and the compare tool.

* tool tests need nothing but the tool module (synthetic records, a fake HTTP server);
* the fullgraph test traces the decoder-layer forward with and without the stage switch;
* the engine tests boot the real vLLM engine on CPU (TP 2, DCP 2) on a tiny checkpoint:
  two checkpoints that differ in one tensor of one layer must be localised to that
  layer and stage, and an FP8-vs-BF16 sweep must first differ at the first global layer.

Heavy (about 25 engine starts): run it under ``flock /root/heavy.lock``.
"""

import contextlib
import http.server
import json
import os
import shutil
import threading

import pytest
import torch
from torch import nn

from ergo_neuron.config import ATTN_ONLY_ENV, NUM_LAYERS_ENV, last_layer_attn_only

_TOOLS = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "tools")
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("layer_trace", os.path.join(_TOOLS, "layer_trace.py"))
lt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lt)


@pytest.fixture(autouse=True)
def _flags_unset(monkeypatch):
    monkeypatch.delenv(NUM_LAYERS_ENV, raising=False)
    monkeypatch.delenv(ATTN_ONLY_ENV, raising=False)


# -- the switch ---------------------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [(None, False), ("", False), ("0", False), ("false", False),
                                            ("1", True), ("true", True), (" 1 ", True)])
def test_attn_only_parsing(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv(ATTN_ONLY_ENV, value)
    assert last_layer_attn_only() is expected


def test_attn_only_rejects_garbage(monkeypatch):
    monkeypatch.setenv(ATTN_ONLY_ENV, "maybe")
    with pytest.raises(ValueError, match=ATTN_ONLY_ENV):
        last_layer_attn_only()


# -- tool: metrics and comparison -------------------------------------------------------------


def _step(token, values):
    return {"token": token, "values": {str(k): v for k, v in values.items()}}


def test_identical_steps_have_zero_distance():
    s = _step(3, {1: -1.0, 2: -2.0, 3: -0.1})
    m = lt.step_metrics(s, s)
    assert m == {"rel": 0.0, "max_abs": 0.0, "overlap": 1.0, "top1_same": True}


def test_rel_is_the_difference_in_units_of_the_spread():
    a = _step(1, {1: 0.0, 2: 2.0, 3: 4.0})
    b = _step(1, {1: 0.0, 2: 2.0, 3: 3.0})
    m = lt.step_metrics(a, b)
    assert m["rel"] == pytest.approx(1.0 / (8**0.5))  # |diff| = 1, spread = sqrt(4 + 0 + 4)
    assert m["max_abs"] == 1.0 and m["top1_same"]


def test_a_constant_shift_is_not_hidden():
    a = _step(1, {1: 0.0, 2: 1.0, 3: 2.0})
    b = _step(1, {1: 5.0, 2: 6.0, 3: 7.0})
    assert lt.step_metrics(a, b)["rel"] > 1.0


def test_only_shared_tokens_are_compared_and_overlap_is_reported():
    a = _step(1, {1: 0.0, 2: 1.0, 3: 2.0, 4: 3.0})
    b = _step(1, {1: 0.0, 2: 1.0, 7: 9.0, 8: 9.0})
    m = lt.step_metrics(a, b)
    assert m["rel"] == 0.0 and m["overlap"] == 0.5


def test_no_shared_token_is_infinite_distance():
    m = lt.step_metrics(_step(1, {1: 0.0}), _step(2, {2: 0.0}))
    assert m["rel"] == float("inf") and not m["top1_same"]


def _case(prompt, steps):
    return {"prompt_tokens": len(prompt), "prompt_sha": lt.prompt_digest(prompt), "steps": steps}


def test_steps_after_the_first_token_mismatch_are_not_compared():
    p = [5, 6, 7]
    a = _case(p, [_step(1, {1: 0, 2: 1}), _step(2, {1: 0, 2: 1}), _step(3, {1: 0, 2: 1})])
    b = _case(p, [_step(1, {1: 0, 2: 1}), _step(9, {1: 0, 2: 1}), _step(3, {1: 5, 2: 1})])
    rows = lt.compare_case(a, b)
    assert [r["step"] for r in rows] == [0, 1]  # step 1 differs in token: compared, then stop
    assert rows[0]["kind"] == "prefill" and rows[1]["kind"] == "decode" and not rows[1]["same_token"]


def test_different_prompts_are_refused():
    a = _case([1, 2], [_step(1, {1: 0})])
    b = _case([1, 3], [_step(1, {1: 0})])
    with pytest.raises(ValueError, match="different prompts"):
        lt.compare_case(a, b)


def _rec(layers, attn_only, rel_scale, prompt=(1, 2, 3), n_prompt=3000):
    """A record whose logits differ from the base ones by ``rel_scale`` on one entry."""
    base = {1: 0.0, 2: 2.0, 3: 4.0, 4: 1.0}
    vals = dict(base)
    vals[3] += rel_scale
    cases = {"len3000": {"prompt": list(range(n_prompt)), "steps": [(3, vals), (3, vals)]}}
    return lt.make_record({"label": "x", "layers": layers, "attn_only": attn_only}, cases)


def _synth(scales):
    return {(n, a): _rec(n, a, s) for (n, a), s in scales.items()}


def test_point_order_is_attention_then_mlp_layer_by_layer():
    keys = [(2, False), (1, True), (2, True), (1, False)]
    assert sorted(keys, key=lt.point_order) == [(1, True), (1, False), (2, True), (2, False)]


def test_compare_finds_the_first_point_above_the_threshold():
    ref = _synth({(n, a): 0.0 for n in (1, 2, 3, 4) for a in (True, False)})
    got = _synth({(1, True): 0.0, (1, False): 0.0, (2, True): 0.0, (2, False): 0.0,
                  (3, True): 0.0, (3, False): 0.0, (4, True): 0.5, (4, False): 0.6})
    res = lt.compare(ref, got, threshold=0.05, global_every=4)
    f = res["first_above"]
    assert f["layers"] == 4 and f["stage"] == "attn"
    assert "layer 3 (global, MoE)" in f["where"]
    assert [p["max_rel"] == 0.0 for p in res["points"]] == [True] * 6 + [False] * 2
    text = lt.format_report(res)
    assert "FIRST ABOVE" in text and "layer 3 (global, MoE), attention output" in text
    # the worst place is reported with its chunk: the prompt is 3000 tokens, chunks of 2048
    assert f["worst"]["pos"] == 2999 and f["worst"]["chunk"] == 1 and f["worst"]["chunks"] == 2


def test_compare_reports_none_when_everything_is_below_the_threshold():
    ref = _synth({(1, True): 0.0, (1, False): 0.0})
    res = lt.compare(ref, _synth({(1, True): 0.0, (1, False): 0.001}), threshold=0.5)
    assert res["first_above"] is None and "no point above" in lt.format_report(res)


def test_compare_uses_only_the_points_both_sweeps_have():
    ref = _synth({(1, True): 0.0, (2, True): 0.0})
    got = _synth({(2, True): 0.0, (3, True): 0.0})
    assert [(p["layers"], p["stage"]) for p in lt.compare(ref, got)["points"]] == [(2, "attn")]
    with pytest.raises(SystemExit):
        lt.compare(_synth({(1, True): 0.0}), _synth({(5, True): 0.0}))


def test_cli_round_trip_and_json(tmp_path, capsys):
    for d, s in (("a", 0.0), ("b", 0.4)):
        for n, att in ((1, True), (1, False)):
            lt.save_record(str(tmp_path / d), _rec(n, att, s if not (n == 1 and att) else 0.0))
    out = tmp_path / "res.json"
    assert lt._main(["compare", "--a", str(tmp_path / "a"), "--b", str(tmp_path / "b"),
                     "--threshold", "0.05", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "FIRST ABOVE" in printed and "layer 0 (sliding, dense), MLP output" in printed
    assert json.load(open(out))["first_above"]["stage"] == "mlp"


# -- tool: collecting from a server ------------------------------------------------------------


class _Fake(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append(body)
        top = [{f"token_id:{i}": -0.1 * i for i in range(1, 4)} for _ in range(body["max_tokens"])]
        resp = {"choices": [{"logprobs": {"tokens": [f"token_id:{1 + k}" for k in range(len(top))],
                                          "top_logprobs": top}}]}
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_collect_against_a_server(tmp_path):
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        rc = lt._main(["collect", "--url", url, "--model", "m", "--label", "fp8", "--layers", "4",
                       "--stage", "attn", "--out", str(tmp_path), "--lengths", "50", "60", "--steps", "3"])
    finally:
        srv.shutdown()
    assert rc == 0
    sent = _Fake.seen[-1]
    assert sent["temperature"] == 0 and sent["logprobs"] == 20 and sent["return_tokens_as_token_ids"]
    assert isinstance(sent["prompt"], list) and len(sent["prompt"]) == 60
    rec = json.load(open(tmp_path / "L4_attn.json"))
    assert rec["meta"]["layers"] == 4 and rec["meta"]["attn_only"] is True
    assert set(rec["cases"]) == {"len50", "len60"}
    assert [s["token"] for s in rec["cases"]["len50"]["steps"]] == [1, 2, 3]
    # same prompts on a second run: same digest
    assert lt.make_prompt(50, 7 + 50) == _Fake.seen[0]["prompt"]


def test_parse_refuses_text_tokens():
    resp = {"choices": [{"logprobs": {"tokens": ["hello"], "top_logprobs": [{"hello": -1.0}]}}]}
    with pytest.raises(ValueError, match="return_tokens_as_token_ids"):
        lt.parse_completion(resp)


# -- fullgraph trace of the decoder layer ---------------------------------------------------------

from ergo_neuron.model import ErgoDecoderLayer  # noqa: E402


class _Scale(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x, *a):
        return x * self.k


class _Attn(nn.Module):
    def forward(self, x, positions, pe, md, is_decode):
        return x + 1.0


class _Gate(nn.Module):
    def forward(self, x, residual):
        return x + residual


class _Layer(ErgoDecoderLayer):
    """The real forward, with cheap stand-ins for the parts that need a TP group."""

    def __init__(self):
        nn.Module.__init__(self)
        self.dtype = torch.float32
        self.input_layernorm = _Scale(1.0)
        self.self_attn = _Attn()
        self.post_attention_layernorm = _Scale(2.0)
        self.attention_residual_gate = _Gate()
        self.pre_feedforward_layernorm = _Scale(1.0)
        self.post_feedforward_layernorm = _Scale(3.0)
        self.feedforward_residual_gate = _Gate()
        self.attn_only = False

    def _ffn(self, x, is_decode, token_mask=None):
        return x * 10.0


def _expected(x, attn_only):
    h = (x + 1.0) * 2.0 + x  # attention block
    return h if attn_only else (h * 10.0) * 3.0 + h


@pytest.mark.parametrize("attn_only", [False, True])
def test_decoder_layer_forward_fullgraph(attn_only):
    layer = _Layer()
    layer.attn_only = attn_only
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(layer.forward, fullgraph=True, backend=backend)
    x = torch.randn(4, 8)
    out = compiled(x, None, None, None, True)
    assert len(graphs) == 1  # one graph, no break
    assert torch.allclose(out, _expected(x, attn_only))
    # eager and compiled agree, and the switch really skips the MLP
    assert torch.equal(out, layer(x, None, None, None, True))


def test_attn_only_false_is_the_old_forward():
    """The flag-off layer returns the full layer: the default path is unchanged."""
    layer = _Layer()
    x = torch.randn(3, 5)
    assert torch.allclose(layer(x, None, None, None, False), _expected(x, False))
    assert not torch.allclose(_expected(x, True), _expected(x, False))


# -- engine -------------------------------------------------------------------------------------

pytest.importorskip("vllm_neuron")
from vllm_neuron import envs  # noqa: E402

from ergo_tiny_ckpt import TINY, make_tiny_checkpoint  # noqa: E402

engine = pytest.mark.skipif(not envs.VLLM_NEURON_CPU_MODE, reason="Set VLLM_NEURON_CPU_MODE=1.")

VOCAB = TINY["vocab_size"]
_ENV = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_NEURON_MIN_KV_BUDGET_GIB": "0",
    "NKI_SIMULATOR": "1",
    "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
    "VLLM_NEURON_ERGO_MOE_REFERENCE": "1",
}
BLOCK, SEG, CHUNK, TP, DCP = 32, 512, 128, 2, 2
STEPS, TOP_K = 4, 20
ARMS = {
    "bf16": {},
    "fp8": dict(kv_cache_dtype="fp8_e4m3", kv_cache_dtype_skip_layers=["sliding_window"]),
}
# shorter than the window (32), and past it inside one chunk
PROMPTS = {f"len{n}": lt.make_prompt(n, 11 + n, 3, VOCAB) for n in (20, 100)}


@contextlib.contextmanager
def _environ(values):
    old = {k: os.environ.get(k) for k in values}
    for k, v in values.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _inspect(worker):
    from ergo_neuron.model import ErgoForCausalLM

    for mod in worker.model_runner.model.modules():
        if isinstance(mod, ErgoForCausalLM):
            return [bool(layer.attn_only) for layer in mod.model.layers]


def _run(ckpt, arm, layers, attn_only_value):
    """One server start: the trace record of PROMPTS at (layers, stage) plus the layers'
    attn_only flags. ``attn_only_value`` is the env text (None leaves it unset)."""
    from vllm import LLM, SamplingParams

    import ergo_neuron  # noqa: F401  (registers the model)
    import ergo_neuron.moe as ergo_moe

    neuron_config = {
        "num_batched_tokens_buckets": [CHUNK], "kv_segment_size_buckets": [SEG],
        "num_seqs_buckets": [1, 2, 4], "on_device_sampling_config": {"all_greedy": True},
    }
    kwargs = dict(ARMS[arm])
    env = dict(_ENV)
    if kwargs:
        neuron_config["fp8_packed_kv"] = True
        env["VLLM_NEURON_FP8_KV_CARRIER"] = "separate"
    env[NUM_LAYERS_ENV] = None if layers is None else str(layers)
    env[ATTN_ONLY_ENV] = attn_only_value
    with _environ(env):
        old_reference, ergo_moe._REFERENCE = ergo_moe._REFERENCE, True
        llm = LLM(
            model=ckpt, dtype="bfloat16", max_num_seqs=4, max_model_len=2048,
            max_num_batched_tokens=CHUNK, block_size=BLOCK, tensor_parallel_size=TP,
            decode_context_parallel_size=DCP, distributed_executor_backend="mp",
            enforce_eager=True, enable_prefix_caching=True, enable_chunked_prefill=True,
            skip_tokenizer_init=True, num_gpu_blocks_override=256, max_logprobs=-1,
            logprobs_mode="raw_logits", async_scheduling=False,
            additional_config={"neuron_config": neuron_config}, **kwargs,
        )
        try:
            flags = llm.collective_rpc(_inspect)
            cases = {}
            for name, p in PROMPTS.items():
                o = llm.generate([{"prompt_token_ids": p}],
                                 SamplingParams(temperature=0.0, max_tokens=STEPS, ignore_eos=True,
                                                logprobs=TOP_K))[0].outputs[0]
                cases[name] = {"prompt": p, "steps": [
                    (t, {i: lp.logprob for i, lp in step.items()}) for t, step in zip(o.token_ids, o.logprobs)
                ]}
        finally:
            llm.llm_engine.engine_core.shutdown()
            ergo_moe._REFERENCE = old_reference
    n = len(flags[0]) if flags and flags[0] else layers
    meta = {"label": arm, "layers": n, "attn_only": attn_only_value == "1"}
    return lt.make_record(meta, cases), flags


_CACHE: dict = {}


def _point(ckpt_key, ckpts, arm, layers, attn_only):
    key = (ckpt_key, arm, layers, attn_only)
    if key not in _CACHE:
        _CACHE[key] = _run(ckpts[ckpt_key], arm, layers, "1" if attn_only else None)
    return _CACHE[key]


def _perturbed(src, dst, tensor, factor):
    from safetensors.torch import load_file, save_file

    shutil.copytree(src, dst)
    path = os.path.join(dst, "model.safetensors")
    t = load_file(path)
    t[tensor] = (t[tensor].float() * factor).to(t[tensor].dtype)
    save_file(t, path, metadata={"format": "pt"})
    return dst


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    root = tmp_path_factory.mktemp("trace")
    base = make_tiny_checkpoint(str(root / "base"))
    return {
        "base": base,
        # layer 2 (sliding, MoE): the query norm changes what its attention reads
        "attn2": _perturbed(base, str(root / "attn2"), "layers.2.attention.q_norm.weight", 3.0),
        # layer 2: only what happens after its MLP changes
        "mlp2": _perturbed(base, str(root / "mlp2"), "layers.2.post_ffn_norm.weight", 2.0),
    }


# N=1 has no global layer, which DCP > 1 refuses; N=2 is the first point that can start
POINTS = [(2, True), (2, False), (3, True), (3, False)]


def _engine_sweep(ckpt_key, ckpts, arm="bf16", points=POINTS):
    return {p: _point(ckpt_key, ckpts, arm, *p)[0] for p in points}


@engine
def test_switch_marks_only_the_last_layer(ckpts):
    _, flags = _point("base", ckpts, "bf16", 3, True)
    assert all(f == [False, False, True] for f in flags)
    _, flags = _point("base", ckpts, "bf16", 3, False)
    assert all(f == [False, False, False] for f in flags)


@engine
def test_switch_off_logits_equal_the_run_without_it(ckpts):
    """Flag unset, '0' and the plain 4-layer model give the same logits (default path unchanged)."""
    unset, _ = _point("base", ckpts, "bf16", None, False)
    zero, flags = _run(ckpts["base"], "bf16", None, "0")
    assert all(f == [False] * 4 for f in flags)
    res = lt.compare({(4, False): unset}, {(4, False): zero}, threshold=0.0)
    assert res["first_above"] is None and res["points"][0]["max_rel"] == 0.0
    assert unset["meta"]["layers"] == 4


@engine
def test_attention_stage_differs_from_the_full_layer(ckpts):
    """The two stages of one layer are different outputs (the switch does something)."""
    attn, mlp = _point("base", ckpts, "bf16", 3, True)[0], _point("base", ckpts, "bf16", 3, False)[0]
    res = lt.compare({(3, False): attn}, {(3, False): mlp}, threshold=0.01)
    assert res["first_above"] is not None


@engine
def test_a_change_in_one_layers_attention_is_localised_to_that_layer_and_stage(ckpts):
    res = lt.compare(_engine_sweep("base", ckpts), _engine_sweep("attn2", ckpts), threshold=1e-3,
                     global_every=TINY["global_attention_every_n_layers"])
    f = res["first_above"]
    assert (f["layers"], f["stage"]) == (3, "attn"), lt.format_report(res)
    assert "layer 2 (sliding, MoE), attention output" in f["where"]
    before = [p for p in res["points"] if p["layers"] < 3]
    assert len(before) == 2 and all(p["max_rel"] == 0.0 for p in before)  # bit-identical until layer 2


@engine
def test_a_change_in_one_layers_mlp_is_localised_to_that_layer_and_stage(ckpts):
    res = lt.compare(_engine_sweep("base", ckpts), _engine_sweep("mlp2", ckpts), threshold=1e-3,
                     global_every=TINY["global_attention_every_n_layers"])
    f = res["first_above"]
    assert (f["layers"], f["stage"]) == (3, "mlp"), lt.format_report(res)
    by = {(p["layers"], p["stage"]): p["max_rel"] for p in res["points"]}
    assert by[(3, "attn")] == 0.0  # the attention of that very layer is untouched
    assert all(v == 0.0 for k, v in by.items() if k != (3, "mlp"))


@engine
def test_fp8_global_kv_first_differs_at_the_first_global_layer(ckpts):
    """Sliding layers keep BF16 KV in both arms; the first global layer is layer 1, so the
    first point (attention of layer 1) already differs and is reported as that layer."""
    pts = [(2, True), (2, False)]
    res = lt.compare(_engine_sweep("base", ckpts, "bf16", pts), _engine_sweep("base", ckpts, "fp8", pts),
                     threshold=1e-4, global_every=TINY["global_attention_every_n_layers"])
    by = {(p["layers"], p["stage"]): p["max_rel"] for p in res["points"]}
    assert by[(2, "attn")] > 1e-4, lt.format_report(res)
    f = res["first_above"]
    assert (f["layers"], f["stage"]) == (2, "attn") and "layer 1 (global, MoE)" in f["where"]
