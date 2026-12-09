"""Plan phase 3: norm preservation inside the optimizer search.

Checks each norm mode's invariant on every weight layout, and that a reversible trial
with a norm mode (applied as the real weight edit, then restored from a
WeightSnapshot) scores exactly what the permanent checkpoint edit produces.
"""
import copy

import pytest
import torch

from ablate_weights import (
    WeightSnapshot,
    orthogonalize_matrix,
    orthonormal_basis,
    residual_write_parameters,
)
from ablation_config import AblationConfig, Kernel, apply_config
from test_subspace_and_optimize import H, _ToyMoE

LAYOUTS = {
    "2d": (H, 7),            # [d_model, in]
    "3d_out_mid": (4, H, 5),  # [E, d_model, in]
    "3d_out_last": (4, 5, H),  # [E, in, d_model] (HF packed)
}


def _d_model_axis(shape):
    return 0 if len(shape) == 2 else shape.index(H, 1)


def _project_coeffs(w, basis, axis):
    """basis^T applied along the d_model axis: the component the weight writes."""
    return torch.tensordot(w.movedim(axis, -1), basis.T, dims=1)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_column_mode_keeps_input_column_norms_and_removes_the_direction(layout):
    torch.manual_seed(0)
    shape = LAYOUTS[layout]
    w = torch.randn(*shape)
    basis = orthonormal_basis(torch.randn(2, H))
    axis = _d_model_axis(shape)
    out = orthogonalize_matrix(w, basis, norm_mode="column")
    assert torch.allclose(out.norm(dim=axis), w.norm(dim=axis), atol=1e-5)
    assert _project_coeffs(out, basis, axis).abs().max() < 1e-5
    # The legacy flag means the same thing.
    assert torch.equal(out, orthogonalize_matrix(w, basis, preserve_norms=True))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_row_mode_keeps_d_model_row_norms_and_leaks_the_direction_back(layout):
    torch.manual_seed(1)
    shape = LAYOUTS[layout]
    w = torch.randn(*shape)
    basis = orthonormal_basis(torch.randn(1, H))
    axis = _d_model_axis(shape)
    row_axis = 1 if len(shape) == 2 else 3 - axis
    out = orthogonalize_matrix(w, basis, norm_mode="row")
    assert torch.allclose(out.norm(dim=row_axis), w.norm(dim=row_axis), atol=1e-5)
    # Per-row rescaling re-introduces part of the direction (Heretic's MPOA leak).
    assert _project_coeffs(out, basis, axis).abs().max() > 1e-3


def test_none_mode_is_the_plain_projection():
    torch.manual_seed(2)
    w = torch.randn(H, 7)
    v = orthonormal_basis(torch.randn(1, H))[0]
    out = orthogonalize_matrix(w, v, norm_mode="none", strength=0.7)
    assert torch.allclose(out, w - 0.7 * torch.outer(v, v @ w), atol=1e-6)


def test_unknown_norm_mode_is_rejected():
    with pytest.raises(ValueError):
        orthogonalize_matrix(torch.randn(H, 3), torch.randn(H), norm_mode="sideways")
    with pytest.raises(ValueError):
        _cfg(norm_mode="sideways")


def test_configs_without_norm_mode_load_as_none():
    d = _cfg().to_dict()
    d.pop("norm_mode")
    assert AblationConfig.from_dict(d).norm_mode == "none"
    assert AblationConfig.from_dict(_cfg(norm_mode="row").to_dict()).norm_mode == "row"


def _cfg(**kw):
    kernel = Kernel(1.2, 1.5, 0.6, 3.0)
    return AblationConfig(direction_index=1.4, attn=kernel, mlp=kernel, embed_weight=0.5, **kw)


def _fixture(seed=3):
    torch.manual_seed(seed)
    model = _ToyMoE()
    directions = torch.nn.functional.normalize(torch.randn(4, H), dim=-1)
    subspace = torch.stack([orthonormal_basis(torch.randn(3, H)) for _ in range(4)])
    ranking = [(0, 1), (2, 3), (1, 0)]
    ids = torch.randint(0, 20, (2, 6))
    return model, directions, subspace, ranking, ids


def _state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


@pytest.mark.parametrize("norm_mode", ["column", "row"])
@pytest.mark.parametrize("storage", ["device", "cpu"])
def test_weight_trial_equals_permanent_edit_and_restores_exactly(norm_mode, storage):
    model, directions, subspace, ranking, ids = _fixture()
    before = _state(model)
    permanent = copy.deepcopy(model)
    cfg = _cfg(extra_strengths=[0.8, 0.0], router_strength=0.9, damp_experts=2,
               damp_alpha=0.5, norm_mode=norm_mode)

    snapshot = WeightSnapshot(model, storage=storage)
    undo = apply_config(model, cfg, directions, subspace, ranking, reversible=True,
                        snapshot=snapshot)
    with torch.no_grad():
        trial = model(ids)
    undo()
    apply_config(permanent, cfg, directions, subspace, ranking, reversible=False)
    with torch.no_grad():
        assert torch.equal(trial, permanent(ids))
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_one_snapshot_serves_many_trials_of_mixed_modes():
    model, directions, subspace, ranking, ids = _fixture(seed=5)
    before = _state(model)
    snapshot = WeightSnapshot(model, storage="device")
    for mode, damp in [("column", 2), ("none", 0), ("row", 3), ("column", 0)]:
        cfg = _cfg(norm_mode=mode, damp_experts=damp, damp_alpha=0.4 if damp else 0.0)
        reference = copy.deepcopy(model)
        apply_config(reference, cfg, directions, subspace, ranking, reversible=False)
        undo = apply_config(model, cfg, directions, subspace, ranking, reversible=True,
                            snapshot=snapshot)
        with torch.no_grad():
            got = model(ids)
            want = reference(ids)
        undo()
        # Hooks ("none") match to float tolerance; weight trials match bit for bit.
        assert torch.allclose(got, want, atol=1e-5)
        after = model.state_dict()
        assert all(torch.equal(before[k], after[k]) for k in before), mode


def test_apply_config_makes_its_own_snapshot_when_none_is_given():
    model, directions, subspace, ranking, ids = _fixture(seed=7)
    before = _state(model)
    undo = apply_config(model, _cfg(norm_mode="column"), directions, subspace, ranking)
    undo()
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_snapshot_covers_embedding_writes_and_optionally_routers():
    model = _ToyMoE()
    params = residual_write_parameters(model)
    ids = {id(p) for p, _ in params}
    layer = model.model.layers[0]
    assert id(model.embed.weight) in ids
    assert id(layer.self_attn.o_proj.weight) in ids and id(layer.self_attn.o_proj.bias) in ids
    assert id(layer.mlp.experts.down_proj) in ids
    assert id(layer.mlp.shared_expert.down_proj.weight) in ids
    assert id(layer.mlp.gate.weight) not in ids
    with_routers = {id(p) for p, _ in residual_write_parameters(model, include_routers=True)}
    assert id(layer.mlp.gate.weight) in with_routers


qwen3_5_moe = pytest.importorskip("transformers.models.qwen3_5_moe")


def _tiny_qwen3_5_moe():
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    torch.manual_seed(0)
    config = Qwen3_5MoeTextConfig(
        vocab_size=128, hidden_size=32, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_experts=8, num_experts_per_tok=2,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    return Qwen3_5MoeForCausalLM(config).eval()


@pytest.mark.parametrize("norm_mode", ["column", "row"])
def test_packed_qwen3_5_moe_weight_trial_equals_checkpoint_edit(norm_mode):
    model = _tiny_qwen3_5_moe()
    before = _state(model)
    permanent = copy.deepcopy(model)
    hidden = model.config.hidden_size
    directions = torch.nn.functional.normalize(torch.randn(4, hidden), dim=-1)
    cfg = AblationConfig(
        direction_index=1.6, attn=Kernel(1.1, 2.0, 0.5, 3.0), mlp=Kernel(1.3, 1.0, 0.4, 3.0),
        embed_weight=0.4, damp_experts=2, damp_alpha=0.3, norm_mode=norm_mode,
    )
    ranking = [(1, 3), (2, 5)]
    ids = torch.randint(0, 128, (2, 7))

    undo = apply_config(model, cfg, directions, None, ranking, reversible=True)
    with torch.no_grad():
        trial = model(ids).logits
    undo()
    apply_config(permanent, cfg, directions, None, ranking, reversible=False)
    with torch.no_grad():
        assert torch.equal(trial, permanent(ids).logits)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_seed_keeps_router_edits_and_maps_their_absence_to_off():
    from ablation_config import seed_router_params

    v2_like = _cfg(router_strength=0.0, damp_experts=15, damp_alpha=0.35)
    assert seed_router_params(v2_like, 64) == {
        "router_strength_on": False, "router_strength": 0.5, "damp_experts": 15, "damp_alpha": 0.35,
    }
    routed = _cfg(router_strength=0.9, damp_experts=80, damp_alpha=1.2)
    assert seed_router_params(routed, 64) == {
        "router_strength_on": True, "router_strength": 0.9, "damp_experts": 64, "damp_alpha": 1.0,
    }
    assert seed_router_params(_cfg(), 64) == {
        "router_strength_on": False, "router_strength": 0.5, "damp_experts": 0,
    }
