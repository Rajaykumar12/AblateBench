"""Plan phase 5: export an ablation edit as a PEFT LoRA adapter.

The adapter is found from the edit itself, not from a formula. The exporter
snapshots the base weights, applies the permanent edit, takes the difference of
every changed tensor, factors it with an SVD, and restores the base. It then fills
the factors into a PEFT adapter and checks each module's `get_delta_weight` against
the factored difference.

Without norm preservation the edit is `dW = -s * Q^T diag(r) Q W`, which has rank
k (the number of directions) for every write, the embedding included. So a rank-k
adapter reproduces it up to float error. Norm preservation ("column"/"row") and
expert damping are not low-rank. The exporter measures how much of each difference a
rank-r adapter misses, and refuses when that error exceeds `max_rel_error` unless
the caller raises the rank or accepts the error. The merged checkpoint stays the
exact form.

Packed 3-D expert tensors (Qwen3.5-MoE) use PEFT's `target_parameters`, with one
rank-r factor pair per expert. Edited biases can't be expressed and are refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable

import torch
import torch.nn as nn

from ablate_weights import WeightSnapshot


class NotLowRankError(ValueError):
    """The edit needs a higher adapter rank than requested."""


@dataclass
class LoraExport:
    rank: int
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]  # param name -> (L, R), dW ~ L @ R
    rel_errors: dict[str, float]
    shapes: dict[str, tuple[int, ...]]
    excess_rel_errors: dict[str, float] = field(default_factory=dict)
    target_modules: list[str] = field(default_factory=list)
    target_parameters: list[str] = field(default_factory=list)

    @property
    def max_rel_error(self) -> float:
        return max(self.rel_errors.values(), default=0.0)

    @property
    def max_excess_rel_error(self) -> float:
        return max(self.excess_rel_errors.values(), default=self.max_rel_error)

    def report(self, top: int = 10) -> dict:
        errors = self.excess_rel_errors or self.rel_errors
        worst = sorted(errors.items(), key=lambda kv: -kv[1])[:top]
        return {
            "rank": self.rank,
            "edited_tensors": len(self.factors),
            "target_modules": len(self.target_modules),
            "target_parameters": len(self.target_parameters),
            "max_rel_error": self.max_rel_error,
            "max_excess_rel_error": self.max_excess_rel_error,
            "worst_rel_errors": dict(worst),
        }


def _dtype_rounding_floor(tensor: torch.Tensor) -> float:
    """Expected Frobenius norm of dtype rounding error on `tensor`."""
    eps = torch.finfo(tensor.dtype).eps if tensor.is_floating_point() else 0.0
    return float((eps / math.sqrt(12.0)) * torch.linalg.vector_norm(tensor, dtype=torch.float32))


def low_rank_factors(delta: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Best rank-`rank` factorization `delta ~ L @ R` of a [m, n] or batched
    [E, m, n] float tensor, and the relative Frobenius error it leaves
    (over the whole tensor). The singular values are split evenly between L and R."""
    u, s, vh = torch.linalg.svd(delta.float(), full_matrices=False)
    total = s.square().sum()
    r = min(rank, s.shape[-1])
    tail = s[..., r:].square().sum()
    rel_err = float((tail / total).sqrt()) if total > 0 else 0.0
    root = s[..., :r].sqrt()
    left = u[..., :, :r] * root.unsqueeze(-2)
    right = root.unsqueeze(-1) * vh[..., :r, :]
    return left, right, rel_err


def compute_lora_export(
    model: nn.Module,
    apply_edit: Callable[[], None],
    rank: int,
    max_rel_error: float = 1e-2,
    storage: str = "auto",
    on_edited: Callable[[], None] | None = None,
) -> LoraExport:
    """Run `apply_edit()` (a permanent in-place edit, such as
    `apply_config(..., reversible=False)`) on `model`, factor every changed
    parameter at `rank`, then restore the model to its original weights.
    `on_edited` runs while the edit is applied, for example to record the edited
    model's outputs. Raises NotLowRankError when any tensor's error exceeds
    `max_rel_error`."""
    if rank < 1:
        raise ValueError("rank must be >= 1")
    snapshot = WeightSnapshot(model, storage=storage, include_routers=True, copy=True)
    names = {id(p): n for n, p in model.named_parameters(remove_duplicate=False)}
    try:
        apply_edit()
        if on_edited is not None:
            on_edited()
        export = LoraExport(rank=rank, factors={}, rel_errors={}, shapes={})
        for i, (param, _) in enumerate(snapshot.params):
            original = snapshot.original(i).to(param.device)
            if torch.equal(param.data, original):
                continue
            name = names[id(param)]
            if name.endswith(".bias"):
                raise NotImplementedError(
                    f"{name}: the edit changes a bias, which a LoRA adapter can't express"
                )
            delta = param.data.float() - original.float()
            left, right, err = low_rank_factors(delta, rank)
            dnorm = float(torch.linalg.vector_norm(delta))
            tail = err * dnorm
            noise = _dtype_rounding_floor(original)
            excess_err = math.sqrt(max(0.0, tail * tail - noise * noise)) / dnorm if dnorm > 0 else 0.0
            export.factors[name] = (left.cpu(), right.cpu())
            export.rel_errors[name] = err
            export.excess_rel_errors[name] = excess_err
            export.shapes[name] = tuple(param.shape)
            del delta, original
    finally:
        snapshot.restore()

    for name in export.factors:
        owner_name, attr = name.rsplit(".", 1)
        owner = model.get_submodule(owner_name)
        if isinstance(owner, (nn.Linear, nn.Embedding)) and attr == "weight":
            export.target_modules.append(owner_name)
        else:
            export.target_parameters.append(name)

    if export.max_excess_rel_error > max_rel_error:
        worst = ", ".join(f"{n} ({e:.3f})" for n, e in list(export.report(3)["worst_rel_errors"].items()))
        raise NotLowRankError(
            f"a rank-{rank} adapter misses up to {export.max_excess_rel_error:.1%} of the edit "
            f"(limit {max_rel_error:.1%}); worst: {worst}. Norm preservation and expert "
            "damping are not low-rank: raise the rank, raise the error limit, or use "
            "the merged checkpoint."
        )
    return export


def save_adapter(peft_model, out_dir: str) -> None:
    """Save only the LoRA factors. PEFT's default ("auto") also saves the full base
    embedding whenever the embedding is a LoRA target (it assumes the vocabulary
    was resized); the edit leaves the base embedding unchanged, so that copy would
    be ~1 GB of unchanged base weights in a ~0.1 GB adapter."""
    peft_model.save_pretrained(out_dir, save_embedding_layers=False)


def build_peft_adapter(model: nn.Module, export: LoraExport, verify_tol: float = 1e-3):
    """Wrap `model` (with its original weights) in a PEFT LoRA adapter holding
    `export`'s factors. Returns the PeftModel. Each module's delta, as PEFT computes
    it, is checked against L @ R."""
    from peft import LoraConfig, TaskType, get_peft_model
    from peft.tuners.lora.layer import Embedding as LoraEmbedding
    from peft.tuners.lora.layer import Linear as LoraLinear
    from peft.tuners.lora.layer import ParamWrapper

    config = LoraConfig(
        r=export.rank,
        lora_alpha=export.rank,  # scaling = alpha / r = 1
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=export.target_modules or None,
        target_parameters=export.target_parameters or None,
    )
    peft_model = get_peft_model(model, config)
    prefix = "base_model.model."
    filled: set[str] = set()

    for module_name, module in peft_model.named_modules():
        base = module_name[len(prefix):] if module_name.startswith(prefix) else module_name
        if isinstance(module, ParamWrapper):
            key = f"{base}.{module.parameter_name}"
        elif isinstance(module, (LoraLinear, LoraEmbedding)):
            key = f"{base}.weight"
        else:
            continue
        if key not in export.factors or key in filled:
            continue
        left, right = export.factors[key]
        _fill(module, left, right)
        want = (left @ right).reshape(export.shapes[key])
        got_t = module.get_delta_weight("default")
        got = got_t.float().cpu()
        # PEFT ParamWrapper stores/computes in param.dtype (e.g. bfloat16), so scale
        # the verification tolerance by that dtype's precision when coarser than verify_tol.
        tol = max(verify_tol, 4.0 * torch.finfo(got_t.dtype).eps) if got_t.is_floating_point() else verify_tol
        scale = want.norm().clamp_min(1e-12)
        if (got - want).norm() / scale > tol:
            raise RuntimeError(f"{key}: PEFT's delta does not match the factored edit")
        filled.add(key)

    missing = set(export.factors) - filled
    if missing:
        raise RuntimeError(f"no LoRA layer was created for: {sorted(missing)[:5]}")
    return peft_model


@torch.no_grad()
def _fill(module, left: torch.Tensor, right: torch.Tensor) -> None:
    from peft.tuners.lora.layer import Embedding as LoraEmbedding
    from peft.tuners.lora.layer import ParamWrapper

    def put(target: torch.Tensor, value: torch.Tensor):
        target.copy_(value.to(device=target.device, dtype=target.dtype))

    if isinstance(module, LoraEmbedding):
        # PEFT: delta = (B @ A)^T with A [r, num_embeddings], B [dim, r].
        put(module.lora_embedding_A["default"], left.T)
        put(module.lora_embedding_B["default"], right.T)
        return
    a = module.lora_A["default"].weight
    b = module.lora_B["default"].weight
    if not isinstance(module, ParamWrapper) or module.num_experts == 1:
        put(b, left)   # delta = B @ A, [out, in]
        put(a, right)
        return
    # Packed experts: A is [E*r, in] viewed as (E, r, in); B is [out, r*E] viewed as
    # (out, r, E). Each expert's delta is B_e @ A_e, transposed unless PEFT swapped
    # in/out features for this parameter's layout.
    n_exp, r = module.num_experts, left.shape[-1]
    if module._did_swap_in_out_features:
        b_e, a_e = left, right                                  # [E, d1, r], [E, r, d2]
    else:
        b_e, a_e = right.transpose(-2, -1), left.transpose(-2, -1)
    put(a, a_e.reshape(n_exp * r, a_e.shape[-1]))
    put(b, b_e.permute(1, 2, 0).reshape(b_e.shape[1], r * n_exp))
