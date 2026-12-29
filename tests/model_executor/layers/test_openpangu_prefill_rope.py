# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the three OpenPangu forwards with a counting paged backend."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.models import openpangu_v2 as model


class Paged:
    def __init__(self, calls):
        self.calls = calls

    def prepare_rotary(self, positions, theta, dim, interleaved, max_len):
        self.calls.append(positions.clone())
        return positions.float().clone(), lambda x, phase, interleaved: x

    def __call__(self, layer, meta, x, positions, q, qn, qr, kv, kr, phase, graph):
        assert torch.equal(phase, positions.float())
        return phase[:, None].expand(-1, 2)


class Attention:
    def __init__(self, i, calls):
        self.cfg = NS(
            qk_nope_head_dim=1,
            qk_rope_head_dim=1,
            kv_lora_rank=1,
            rope_interleave=False,
            rope_theta=10000,
        )
        self.prefix = str(i)
        self.mome = NS(prefix="state", kv_cache=(None,) * 3)
        self.kv_cache = (None,) * 3
        self.checkpoint_all = False
        self.decode_width = 1
        self.paged_mla = Paged(calls)
        self.n = 1
        self.max_model_len = 131072
        self.qa_conv = self.compresskv_conv = self.o_conv = None

    __call__ = model.FlashMLA.forward
    conv = staticmethod(lambda op, t, *args: t)
    q_a_layernorm = q_a_proj = kv_a_proj_with_mqa = kv_a_layernorm = torch.clone
    q_b_proj = o_proj = staticmethod(lambda t: (t,))


class Mixer:
    def __call__(self, streams):
        return streams[:, 0], None, None

    def expand(self, streams, x, post, mix):
        return x.unsqueeze(1)


class Block:
    def __init__(self, i, calls):
        self.self_attn = Attention(i, calls)
        self.attn_mhc_module = self.mlp_mhc_module = Mixer()
        self.block_post_layernorm = None

    __call__ = model.FlashBlock.forward
    input_layernorm = post_attention_layernorm = torch.clone
    pre_mlp_layernorm = mlp = post_mlp_layernorm = torch.clone


@pytest.fixture
def run(monkeypatch):
    calls = []
    layers = [Block(i, calls) for i in range(4)]
    metadata = {
        str(i): NS(
            actual_seq_lengths_q=[3],
            seq_lens_list=[3],
            query_start_loc=torch.tensor([0, 3]),
            num_prefills=1,
            num_decodes=0,
        )
        for i in range(4)
    }
    metadata["state"] = torch.tensor([1, 1, 1, 0])
    ctx = NS(cudagraph_runtime_mode=model.CUDAGraphMode.NONE, attn_metadata=metadata)
    monkeypatch.setattr(model, "get_forward_context", lambda: ctx)
    backbone = NS(
        config=NS(mhc_num_stream=1),
        layers=layers,
        share_prefill_rope=True,
        merge_mhc_module=lambda x: x[:, 0],
        norm=torch.clone,
    )
    positions = torch.tensor([127, 128, 129, 999])

    def forward():
        calls.clear()
        return model.FlashBackbone.forward(backbone, torch.zeros(4, 2), positions)

    return backbone, positions, ctx, calls, forward


def test_reuse_is_forward_local(run):
    backbone, positions, _, calls, forward = run
    backbone.share_prefill_rope = False
    ref = forward()
    assert len(calls) == 4
    backbone.share_prefill_rope = True
    assert torch.equal(ref, forward())
    assert len(calls) == 1
    positions.copy_(torch.tensor([131071, 0, 7, 42]))
    assert forward()[:, 0].tolist() == [131071, 0, 7, 0]
    assert len(calls) == 1


@pytest.mark.parametrize("change", ["length", "theta", "backend", "limit", "mode"])
def test_split_by_rotary_inputs(run, change):
    backbone, _, ctx, calls, forward = run
    attn = backbone.layers[1].self_attn
    if change == "length":
        ctx.attn_metadata["1"].actual_seq_lengths_q = [2]
    elif change == "theta":
        attn.cfg.rope_theta *= 2
    elif change == "backend":

        class OtherPaged(Paged):
            pass

        attn.paged_mla = OtherPaged(calls)
    elif change == "limit":
        attn.max_model_len = 4096
    else:
        attn.cfg.rope_interleave = True
    forward()
    assert len(calls) == 2


@pytest.mark.parametrize("case", ["graph", "mixed", "decode", "unknown"])
def test_fallback(run, case):
    _, _, ctx, calls, forward = run
    if case == "graph":
        ctx.cudagraph_runtime_mode = model.CUDAGraphMode.FULL
    else:
        for i in range(4):
            m = ctx.attn_metadata[str(i)]
            if case == "unknown":
                del m.num_decodes
            else:
                m.num_prefills = int(case == "mixed")
                m.num_decodes = 1
    forward()
    assert len(calls) == 4


def test_full_prefill_budget(run):
    backbone, _, ctx, calls, _ = run
    positions = torch.arange(4096, 8192)
    x = torch.zeros(4096, 2)
    for i in range(4):
        m = ctx.attn_metadata[str(i)]
        m.actual_seq_lengths_q = [4096]
        m.seq_lens_list = [8192]
        m.query_start_loc = torch.tensor([0, 4096])
    out = model.FlashBackbone.forward(backbone, x, positions)
    assert len(calls) == 1
    assert torch.equal(out[:, 0], positions.float())
