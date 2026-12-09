"""Plan phase 5: LoRA adapter export of an ablation edit."""
import copy
import json

import pytest
import torch

pytest.importorskip("peft")
pytest.importorskip("transformers.models.qwen3_5_moe")

from ablate_weights import orthonormal_basis  # noqa: E402
from ablation_config import AblationConfig, Kernel, apply_config  # noqa: E402
from export_lora import NotLowRankError, build_peft_adapter, compute_lora_export, low_rank_factors, save_adapter  # noqa: E402

KERNELS = dict(attn=Kernel(1.1, 2.0, 0.5, 3.0), mlp=Kernel(1.3, 1.0, 0.4, 3.0))


def _dense():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=96, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    return Qwen3_5ForCausalLM(config).eval()


def _moe():
    from test_norm_modes import _tiny_qwen3_5_moe

    return _tiny_qwen3_5_moe()


MODELS = {"dense": _dense, "moe": _moe}


def _directions(model, seed=1):
    torch.manual_seed(seed)
    hidden = model.config.hidden_size
    directions = torch.nn.functional.normalize(torch.randn(4, hidden), dim=-1)
    subspace = torch.stack([orthonormal_basis(torch.randn(3, hidden)) for _ in range(4)])
    return directions, subspace


def _logits(model, ids):
    with torch.no_grad():
        return model(ids).logits


def test_low_rank_factors_are_exact_for_low_rank_input_and_report_the_tail():
    torch.manual_seed(0)
    delta = torch.randn(4, 9, 2) @ torch.randn(4, 2, 7)  # rank 2 per expert
    left, right, err = low_rank_factors(delta, 2)
    assert torch.allclose(left @ right, delta, atol=1e-5) and err < 1e-6
    _, _, err1 = low_rank_factors(delta, 1)
    assert err1 > 0.05


@pytest.mark.parametrize("kind", MODELS)
def test_adapter_reproduces_the_edit_and_survives_save_and_reload(kind, tmp_path):
    from peft import PeftModel

    model = MODELS[kind]()
    fresh_base = copy.deepcopy(model)
    edited = copy.deepcopy(model)
    directions, subspace = _directions(model)
    cfg = AblationConfig(direction_index=1.6, embed_weight=0.4, extra_strengths=[0.7, 0.0], **KERNELS)
    ids = torch.randint(0, model.config.vocab_size, (2, 7))
    apply_config(edited, cfg, directions, subspace, reversible=False)
    want = _logits(edited, ids)
    base_logits = _logits(model, ids)

    export = compute_lora_export(
        model, lambda: apply_config(model, cfg, directions, subspace, reversible=False),
        rank=cfg.n_directions,
    )
    assert export.max_rel_error < 1e-4
    # The exporter leaves the base model untouched.
    assert torch.equal(_logits(model, ids), base_logits)
    if kind == "moe":
        assert any(name.endswith("experts.down_proj") for name in export.target_parameters)
    assert any(name.endswith("embed_tokens") for name in export.target_modules)

    peft_model = build_peft_adapter(model, export)
    assert torch.allclose(_logits(peft_model, ids), want, atol=1e-4)
    with peft_model.disable_adapter():
        assert torch.allclose(_logits(peft_model, ids), base_logits, atol=1e-6)

    save_adapter(peft_model, tmp_path)
    assert json.loads((tmp_path / "adapter_config.json").read_text())["task_type"] == "CAUSAL_LM"
    from safetensors import safe_open

    with safe_open(tmp_path / "adapter_model.safetensors", "pt") as f:
        assert not [k for k in f.keys() if "base_layer" in k]  # no copy of the base embedding
    reloaded = PeftModel.from_pretrained(fresh_base, tmp_path)
    assert torch.allclose(_logits(reloaded, ids), want, atol=1e-4)
    merged = reloaded.merge_and_unload()
    assert torch.allclose(_logits(merged, ids), want, atol=1e-4)


@pytest.mark.parametrize("edit", ["column", "damping"])
def test_edits_that_are_not_low_rank_are_refused_unless_accepted(edit):
    model = _moe()
    directions, _ = _directions(model)
    extra = dict(norm_mode="column") if edit == "column" else dict(damp_experts=2, damp_alpha=0.3)
    cfg = AblationConfig(direction_index=1.6, embed_weight=0.0, **KERNELS, **extra)
    ranking = [(1, 3), (2, 5)]
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def apply():
        apply_config(model, cfg, directions, None, ranking, reversible=False)

    with pytest.raises(NotLowRankError):
        compute_lora_export(model, apply, rank=1)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # restored even on failure
    approx = compute_lora_export(model, apply, rank=1, max_rel_error=1.0)
    assert approx.max_rel_error > 1e-2


def test_bfloat16_moe_export_tolerates_dtype_rounding_but_still_rejects_damping(tmp_path):
    from peft import PeftModel

    model = _moe().to(torch.bfloat16)
    fresh_base = copy.deepcopy(model)
    directions, _ = _directions(model)
    cfg = AblationConfig(
        direction_index=1.6, embed_weight=0.33,
        attn=Kernel(1.1, 2.0, 0.5, 3.0), mlp=Kernel(1.3, 1.0, 0.29, 3.0),
    )

    export = compute_lora_export(
        model, lambda: apply_config(model, cfg, directions, None, reversible=False),
        rank=1, max_rel_error=0.01,
    )
    assert export.max_excess_rel_error <= 0.01

    damped = AblationConfig(
        direction_index=1.6, embed_weight=0.0, damp_experts=2, damp_alpha=0.35, **KERNELS,
    )
    with pytest.raises(NotLowRankError):
        compute_lora_export(
            model, lambda: apply_config(model, damped, directions, None, [(1, 3), (2, 5)], reversible=False),
            rank=1, max_rel_error=0.01,
        )

    peft_model = build_peft_adapter(model, export)
    save_adapter(peft_model, tmp_path)
    assert json.loads((tmp_path / "adapter_config.json").read_text())["task_type"] == "CAUSAL_LM"
    reloaded = PeftModel.from_pretrained(fresh_base, tmp_path)
    ids = torch.randint(0, model.config.vocab_size, (2, 7))
    with torch.no_grad():
        assert torch.allclose(peft_model(ids).logits, reloaded(ids).logits, atol=1e-3)
