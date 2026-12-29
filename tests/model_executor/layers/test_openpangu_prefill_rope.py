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


@pytest.mark.parametrize("mode", ["none", "align", "all"])
def test_fia_tiling_forward_scope(run, mode):
    backbone, _, ctx, calls, _ = run
    ctx.cudagraph_runtime_mode = model.CUDAGraphMode.FULL
    positions = torch.arange(639, 671)
    x = torch.zeros(32, 2)
    state = torch.ones(8) if mode == "none" else torch.ones(8, 6)
    other = state.clone()
    other[0] = 0
    ctx.attn_metadata.update(state=state, other=other)
    seen = []

    class Backend(Paged):
        supports_fia_tiling = True

        def __call__(self, *args, fia_tiling=None):
            seen.append((fia_tiling, args[3][3].item()))
            return super().__call__(*args)

    for i, layer in enumerate(backbone.layers):
        attn = layer.self_attn
        attn.mome_block_size = 128
        attn.window = 512
        attn.decode_width = 4
        attn.checkpoint_all = mode == "all"
        attn.conv = lambda op, t, *a, **kw: t
        attn.mome.prefix = "other" if i == 2 else "state"
        # An old backend with no keyword support skips the first producer.
        if i:
            attn.paged_mla = Backend(calls)

    def forward():
        seen.clear()
        return model.FlashBackbone.forward(backbone, x, positions)

    ref = forward()
    assert seen == [(None, 642), (None, 0), (None, 642)]
    backbone.share_fia_tiling = True
    assert torch.equal(forward(), ref)
    first = seen[0][0]
    assert first is not None and first is seen[2][0] and first is not seen[1][0]
    positions.add_(1)
    other.fill_(1)
    forward()
    assert first is not seen[0][0] and seen[0][0] is not seen[1][0]
    assert [end for _, end in seen] == [643] * 3
    backbone.layers[3].self_attn.window = 2048
    forward()
    assert seen[2][0] is None


@pytest.fixture
def batch_decode(monkeypatch):
    calls, conv, tiling = [], [], []

    class Backend(Paged):
        supports_fia_tiling = True

        def prepare_decode_rope(self, positions, states, theta):
            assert len(states) == 17 and theta == 10000
            live = torch.stack(states)[:, :, None] > 0
            masks = torch.where(live, positions.view(1, 8, 4), 0).view(17, 32)
            phase, rotate = self.prepare_rotary(
                masks.flatten(), theta, 64, False, 131072
            )
            return [
                (pos, (pos[::4] > 0).int(), (row, rotate))
                for pos, row in zip(masks, phase.view(17, 32), strict=True)
            ]

        def __call__(self, *args, fia_tiling=None):
            assert torch.equal(args[3].float(), args[9])
            tiling.append(fia_tiling)
            return args[9][:, None].expand(-1, 65).bfloat16()

    def capture(op, t, pages, offsets, slots, flags, *, positions):
        conv.append((slots, flags, positions))
        return t

    layers = [Block(i, calls) for i in range(46)]
    metadata = {str(i): NS(num_prefills=0) for i in range(46)}
    states = [torch.arange(1, 9, dtype=torch.int32) for _ in range(17)]
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        attn.cfg.qk_rope_head_dim = 64
        attn.decode_width, attn.mome_block_size, attn.window = 4, 128, 512
        attn.mome.prefix = f"state{i}"
        metadata[attn.mome.prefix] = states[i % 17]
        attn.paged_mla = Backend(calls)
        attn.conv = capture
    ctx = NS(cudagraph_runtime_mode=model.CUDAGraphMode.FULL, attn_metadata=metadata)
    monkeypatch.setattr(model, "get_forward_context", lambda: ctx)
    backbone = NS(
        config=NS(mhc_num_stream=1),
        layers=layers,
        share_prefill_rope=True,
        share_fia_tiling=True,
        batch_decode_rope=True,
        merge_mhc_module=lambda x: x[:, 0],
        norm=torch.clone,
    )
    backbone._prepare_decode_rope = model.FlashBackbone._prepare_decode_rope.__get__(
        backbone
    )
    x = torch.zeros(32, 65, dtype=torch.bfloat16)
    positions = torch.arange(125, 158)[1:]

    def forward(enabled):
        backbone.batch_decode_rope = enabled
        calls.clear()
        conv.clear()
        tiling.clear()
        output = model.FlashBackbone.forward(backbone, x, positions)
        return output, conv.copy(), tiling.copy(), calls.copy()

    return backbone, metadata, states, positions, x, forward


def test_batch_decode_rope_replay_inputs(batch_decode):
    backbone, meta, states, positions, _, forward = batch_decode
    for n in (8, 5, 7, 8):
        positions.copy_(torch.arange(32) + 120 + n)
        positions[4 * n :] = -9
        for state in states:
            state.copy_(torch.arange(1, 9))
            state[n:] = 0
        states[3][0] = -1
        states[8][1] = 0
        ref, expected, _, base = forward(False)
        out, actual, tiling, calls = forward(True)
        assert len(base) == 46 and len(calls) == 1 and calls[0].shape == (17 * 32,)
        assert torch.equal(ref, out)
        assert len(actual) == len(expected) == 46 * 3
        for i, layer in enumerate(backbone.layers):
            state = meta[layer.self_attn.mome.prefix]
            assert tiling[i] is not None and tiling[i] is tiling[i % 17]
            for j in range(i * 3, i * 3 + 3):
                assert actual[j][0].data_ptr() == state.data_ptr()
                torch.testing.assert_close(actual[j], expected[j], rtol=0, atol=0)
        assert len({id(t) for t in tiling}) == 17
        states.reverse()
        for i in range(46):
            meta[f"state{i}"] = states[i % 17]

    backbone.share_fia_tiling = False
    _, _, tiling, calls = forward(True)
    assert len(calls) == 1 and tiling == [None] * 46


@pytest.mark.parametrize(
    "case",
    [
        "theta",
        "interleave",
        "mode",
        "backend",
        "mixed",
        "dtype",
        "state",
        "alias",
        "cold",
    ],
)
def test_batch_decode_rope_fallback(batch_decode, case):
    backbone, meta, _, positions, x, _ = batch_decode
    attn = backbone.layers[1].self_attn
    if case == "theta":
        attn.cfg.rope_theta *= 2
    elif case == "interleave":
        attn.cfg.rope_interleave = True
    elif case == "mode":
        attn.checkpoint_all = True
    elif case == "backend":
        attn.paged_mla = Paged([])
    elif case == "mixed":
        meta["1"].num_prefills = 1
    elif case == "dtype":
        x = x.float()
    elif case == "state":
        meta["state1"] = meta["state1"][:, None]
    elif case == "alias":
        meta["state1"] = meta["state1"].clone()
    elif case == "cold":
        backbone.layers[0].self_attn.paged_mla.prepare_decode_rope = lambda *a: None
    assert backbone._prepare_decode_rope(x, positions, meta) is None
