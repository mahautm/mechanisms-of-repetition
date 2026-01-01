"""CPU tests on tiny random models (no downloads). Run: pytest -q tests"""
import math

import pytest
import torch
from transformers import AutoModelForCausalLM, GPTNeoXConfig, Olmo2Config, OlmoConfig

from repetition.core.arch import ModelSpec, get_module, resolve_arch
from repetition.core.detect import cut_at_eos, detect, detect_single
from repetition.core.generate import Decoding, generate
from repetition.core.hooks import ablate, capture_z, head_contribution
from repetition.core.init import gpt_neox_orig_

D, H, L, V = 64, 4, 2, 97


def tiny(family):
    common = dict(hidden_size=D, num_attention_heads=H, num_hidden_layers=L, vocab_size=V,
                  intermediate_size=128, max_position_embeddings=512)
    cfg = {"gpt_neox": GPTNeoXConfig(**common, eos_token_id=0, pad_token_id=1),
           "olmo": OlmoConfig(**common, eos_token_id=0, pad_token_id=1),
           "olmo2": Olmo2Config(**common, eos_token_id=0, pad_token_id=1)}[family]
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg).eval()
    spec = ModelSpec(key=f"tiny-{family}", hf_id="none", family=family, tokens_per_step=1, pad_token_id=1,
                     expect=dict(n_layers=L, n_heads=H))
    return m, spec


class Tok:
    pad_token_id, eos_token_id, bos_token_id = 1, 0, None


FAMS = ["gpt_neox", "olmo", "olmo2"]


# ---------------------------------------------------------------- detector
def test_primary_flag_is_exactly_the_paper_detector():
    from repetition.core.detect import detect_cycles
    import random
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randint(0, 40)
        seq = [rng.randint(0, 3) for _ in range(n)]
        if rng.random() < 0.5 and n > 4:               # plant a loop at the end
            p = rng.randint(1, 6)
            seq = seq[: n // 2] + (seq[:p] or [1]) * rng.randint(1, 8)
        c, size, count = detect_cycles(seq)
        assert detect(seq).repeats == (c is not None and count > 1)


def test_trailing_pair_is_not_a_repetition():
    assert not detect([1, 2, 1, 2, 2, 2]).repeats       # legacy: no cycle
    assert not detect([7, 8, 9, 3, 3]).repeats          # "the the" at the end
    assert detect([5, 6, 3, 3, 3, 3]).repeats           # a run of one token needs >= 4 tokens


def test_loop_description_finds_the_real_loop():
    seq = [10, 11, 12, 13, 5, 5] * 20                   # period 6; ends right after a doubled token
    lp = detect(seq)
    assert lp.repeats and (lp.period, lp.onset, lp.n_copies) == (6, 0, 20.0)
    lp = detect([9, 8, 2, 3, 1, 2, 3, 1, 2, 3])          # partial copy extends the onset backwards
    assert (lp.period, lp.onset) == (3, 2)
    assert detect([5, 6, 7, 9, 9, 9, 9, 9]).period == 1 and detect([5, 6, 7, 9, 9, 9, 9, 9]).onset == 3
    assert detect([1, 2, 1, 2, 1, 2]).period == 2


def test_no_cycle_and_single():
    assert not detect([1, 2, 3, 4, 5, 6]).repeats and detect([1, 2, 3, 4, 5, 6]).period == 0
    s = detect_single([0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 7])
    assert s["single"] and s["single_len"] == 5 and s["single_pos"] == 1
    assert not detect_single(list(range(30)))["single"]


def test_cut_at_eos():
    assert cut_at_eos([3, 4, 0, 1, 1], 0) == ([3, 4], 2)
    assert cut_at_eos([3, 4], 0) == ([3, 4], -1)


# ---------------------------------------------------------------- arch + hooks
@pytest.mark.parametrize("fam", FAMS)
def test_resolve_arch(fam):
    m, spec = tiny(fam)
    dims = resolve_arch(m, spec)
    assert dims["n_heads"] == H and dims["head_dim"] == D // H


@pytest.mark.parametrize("fam", FAMS)
def test_head_sum(fam):
    """sum_h c_h + b_O == o_proj output (for OLMo-2: at the o_proj output, before the norm)."""
    m, spec = tiny(fam)
    x = torch.randint(2, V, (2, 7))
    o = get_module(m, spec.paths["o_proj"].format(i=1))
    outs = {}
    hk = o.register_forward_hook(lambda mod, a, out: outs.__setitem__("o", out))
    with capture_z(m, spec, [1]) as z, torch.no_grad():
        m(x)
    hk.remove()
    c = head_contribution(m, spec, 1, z[1], H).sum(-2)
    if o.bias is not None:
        c = c + o.bias
    torch.testing.assert_close(c, outs["o"], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("fam", FAMS)
def test_zero_prehook(fam):
    m, spec = tiny(fam)
    x = torch.randint(2, V, (2, 7))
    with torch.no_grad():
        clean = m(x).logits
        with ablate(m, spec, 0, [], D // H):
            same = m(x).logits
        torch.testing.assert_close(same, clean)            # no ablation == unhooked
        o = get_module(m, spec.paths["o_proj"].format(i=0))
        got = {}
        hk = o.register_forward_hook(lambda mod, a, out: got.__setitem__("o", out))
        with ablate(m, spec, 0, list(range(H)), D // H):
            abl = m(x).logits
        hk.remove()
    bias = o.bias if o.bias is not None else torch.zeros(D)
    torch.testing.assert_close(got["o"], bias.expand_as(got["o"]))   # all heads zeroed -> bias only
    assert not torch.allclose(abl, clean)


def test_single_head_changes_only_that_slice():
    m, spec = tiny("gpt_neox")
    x = torch.randint(2, V, (1, 5))
    with torch.no_grad(), capture_z(m, spec, [0]) as z0:
        m(x)
    zc = z0[0].clone()
    hd = D // H
    with torch.no_grad(), ablate(m, spec, 0, [2], hd):
        o = get_module(m, spec.paths["o_proj"].format(i=0))
        seen = {}
        hk = o.register_forward_pre_hook(lambda mod, a: seen.__setitem__("z", a[0].clone()))
        m(x)
        hk.remove()
    # pre-hooks run in registration order: ours (ablate) first, then the recorder
    assert torch.all(seen["z"][..., 2 * hd:3 * hd] == 0)
    torch.testing.assert_close(seen["z"][..., :2 * hd], zc[..., :2 * hd])


# ---------------------------------------------------------------- generation
@pytest.mark.parametrize("fam", FAMS)
def test_batch_invariance_and_no_prompt_leak(fam):
    """bs=1 and padded bs=N give the same greedy continuations (fp32); gen excludes the prompt."""
    m, spec = tiny(fam)
    g = torch.Generator().manual_seed(1)
    prompts = [torch.randint(2, V, (n,), generator=g).tolist() for n in (3, 6, 9, 12)]
    one = {i: next(generate(m, Tok, [p], 12, Decoding(), 1))[1]["gen"] for i, p in enumerate(prompts)}
    many = dict((i, r["gen"]) for i, r in generate(m, Tok, prompts, 12, Decoding(), 8, token_budget=10_000))
    assert one == many
    rows = dict(generate(m, Tok, prompts, 12, Decoding(), 8, token_budget=10_000))
    for r in rows.values():
        assert len(r["entropy"]) == len(r["gen"]) == len(r["margin"])
        assert all(0 <= e <= math.log(V) + 1e-3 for e in r["entropy"])


def test_sampling_seeded():
    m, spec = tiny("gpt_neox")
    prompts = [[5, 6, 7], [8, 9, 10, 11]]
    d = Decoding(do_sample=True, seed=3)
    a = dict((i, r["gen"]) for i, r in generate(m, Tok, prompts, 10, d, 4))
    b = dict((i, r["gen"]) for i, r in generate(m, Tok, prompts, 10, d, 4))
    assert a == b
    assert Decoding(do_sample=True, seed=3).tag == "sample-T1-p1-k0-s3"
    assert Decoding().tag == "greedy"


# ---------------------------------------------------------------- init
def test_gpt_neox_orig_init_stds():
    cfg = GPTNeoXConfig(hidden_size=256, num_attention_heads=4, num_hidden_layers=4, vocab_size=1000,
                        intermediate_size=1024)
    m = AutoModelForCausalLM.from_config(cfg)
    torch.manual_seed(0)
    gpt_neox_orig_(m)
    sd = dict(m.named_parameters())
    small, wang = math.sqrt(2 / (5 * 256)), 2 / (4 * math.sqrt(256))
    assert abs(sd["gpt_neox.layers.0.attention.dense.weight"].std().item() - wang) / wang < 0.05
    assert abs(sd["gpt_neox.layers.0.attention.query_key_value.weight"].std().item() - small) / small < 0.05
    assert torch.all(sd["gpt_neox.layers.0.attention.dense.bias"] == 0)
    assert torch.all(sd["gpt_neox.layers.0.input_layernorm.weight"] == 1)


# ---------------------------------------------------------------- planning
def test_plan_shards_and_dtype_policy():
    from repetition.core.arch import load_spec
    from repetition.run_sweep import _dtype_for, _exp, plan, shard_of
    tasks = plan(_exp("development"))
    owner = shard_of(tasks, 2)
    assert set(owner) == {t["task_id"] for t in tasks} and set(owner.values()) <= {0, 1}
    spec = load_spec("pythia-70m")                  # without an explicit dtype, checkpoints near step 0 run in float32
    assert [_dtype_for(spec, r, None) for r in ("step0", "init:seed0:orig", "step143000")] == ["float32", "float32", "float16"]


def test_plans_have_unique_dirs():
    from repetition.run_sweep import _exp, plan
    for e in ("smoke", "development", "main", "table1", "decoding", "long1000", "newline", "init_survey", "init_seeds"):
        assert plan(_exp(e))


def test_rope_buffers_stay_fp32_after_load_path():
    """load() casts parameters only; inv_freq must stay float32."""
    m, spec = tiny("olmo2")
    m = m.to(torch.bfloat16)                       # casts the buffers too
    assert any(b.dtype == torch.bfloat16 for n, b in m.named_buffers() if n.endswith("inv_freq"))
    m2, _ = tiny("olmo2")
    for p in m2.parameters():
        p.data = p.data.to(torch.bfloat16)
    assert all(b.dtype == torch.float32 for n, b in m2.named_buffers() if n.endswith("inv_freq"))


def test_score_prompts_matches_full_forward():
    from repetition.core.generate import score_prompts
    m, _ = tiny("gpt_neox")
    prompts = [[5, 6, 7, 8], [9, 10, 11, 12, 13, 14]]
    got = dict(score_prompts(m, Tok, prompts, 8))
    with torch.no_grad():
        lp = torch.log_softmax(m(torch.tensor([prompts[1]])).logits[0, :-1].float(), -1)
    ref = lp.gather(-1, torch.tensor(prompts[1][1:])[:, None])[:, 0]
    assert len(got[1]["prompt_logp"]) == 5 and len(got[0]["prompt_logp"]) == 3
    assert max(abs(a - b) for a, b in zip(got[1]["prompt_logp"], ref.tolist())) < 2e-3
