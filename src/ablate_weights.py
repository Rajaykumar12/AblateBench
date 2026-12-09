"""Stage [5b]: permanent weight-level ablation ("the real abliteration").

Directions may be a single unit vector per layer ([hidden]) or a small orthonormal
refusal subspace per layer ([k, hidden]); both are handled through the projector
P = Q^T Q, so rank 1 is just the k = 1 case.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model_utils import get_decoder_layers, get_residual_writes_by_kind


def orthonormal_basis(directions: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """[hidden] or [k, hidden] -> [k', hidden] with orthonormal rows, in float32.
    Order is kept (row 0 stays the primary direction, up to sign); near-zero rows
    left after Gram-Schmidt are dropped."""
    q = directions.float()
    if q.dim() == 1:
        q = q.unsqueeze(0)
    rows: list[torch.Tensor] = []
    for v in q:
        for r in rows:
            v = v - (v @ r) * r
        n = v.norm()
        if n > eps:
            rows.append(v / n)
    if not rows:
        return torch.zeros(0, q.shape[-1], dtype=torch.float32, device=q.device)
    return torch.stack(rows)


def post_norm_adjusted_direction(post_norm: nn.Module, d_hat: torch.Tensor) -> torch.Tensor:
    """Direction(s) to orthogonalize a projection against when an RMSNorm sits
    between it and the residual add (Gemma 2/3 sandwich norms)."""
    hidden_dim = d_hat.shape[-1]
    param = next(post_norm.parameters())
    ones = torch.ones(1, hidden_dim, dtype=torch.float32, device=param.device)
    g = post_norm(ones).float().squeeze(0)
    u = g * d_hat.to(device=g.device, dtype=torch.float32)
    if u.dim() == 2:
        return orthonormal_basis(u)
    norm = u.norm()
    return u / norm if norm > 0 else u


NORM_MODES = ("none", "column", "row")


def resolve_norm_mode(norm_mode: str | None, preserve_norms: bool = False) -> str:
    """`norm_mode` wins when given; otherwise the legacy `preserve_norms` flag maps
    to "column" (True) or "none" (False)."""
    mode = norm_mode if norm_mode is not None else ("column" if preserve_norms else "none")
    if mode not in NORM_MODES:
        raise ValueError(f"norm_mode must be one of {NORM_MODES}, got {mode!r}")
    return mode


def orthogonalize_matrix(
    weight: torch.Tensor,
    d_hat: torch.Tensor,
    preserve_norms: bool = False,
    eps: float = 1e-8,
    strength: float = 1.0,
    row_strengths: torch.Tensor | None = None,
    norm_mode: str | None = None,
) -> torch.Tensor:
    """Return W' = W - strength * P W, with P the projector onto `d_hat`'s span
    (a unit vector [d_model] or orthonormal rows [k, d_model]).

    Supports:
    - 2D Linear weights: shape [out_features (d_model), in_features]
    - 3D MoE weights: shape [n_experts, d_model, d_hidden] or [n_experts, d_hidden, d_model]

    `norm_mode` (or the legacy `preserve_norms=True`, which means "column"):
    - "none": the plain projection.
    - "column" (grimjim formulation): rescales each *input* column (the d_model-sized
      vector one input feature writes into the residual stream) back to its original
      L2 norm. Scaling columns keeps d_hat^T W' = 0.
    - "row" (Heretic's MPOA): rescales each d_model-indexed *row* back to its original
      norm. That multiplies each output coordinate by a different factor and so
      re-introduces part of d_hat into the outputs. It is kept for comparison: the
      optimizer can search all three modes.

    `row_strengths` ([k]): optional per-direction strength, so the projector becomes
    Q^T diag(row_strengths) Q. `d_hat` must then already be orthonormal rows.
    """
    mode = resolve_norm_mode(norm_mode, preserve_norms)
    orig_dtype = weight.dtype
    w = weight.float()
    q = orthonormal_basis(d_hat.to(device=weight.device))
    d_model = q.shape[-1]
    proj = _projector(q, row_strengths, d_hat)

    if w.dim() == 2 and w.shape[0] == d_model:
        out_axis = 0
        w_new = w - strength * (proj @ w)
    elif w.dim() == 3 and w.shape[1] == d_model:
        out_axis = 1  # [n_experts, d_model, in_features]
        w_new = w - strength * torch.einsum("ij,ejk->eik", proj, w)
    elif w.dim() == 3 and w.shape[2] == d_model:
        out_axis = 2  # [n_experts, in_features, d_model] (HF packed MoE format)
        w_new = w - strength * torch.einsum("ekj,ji->eki", w, proj)
    else:
        raise ValueError(
            f"Unsupported weight shape {tuple(weight.shape)} for d_hat of dim {d_model}"
        )
    if mode != "none":
        # column: the norm is taken along the d_model axis (one vector per input
        # feature); row: along the input axis (one vector per d_model coordinate).
        # Axis 0 of a 3D tensor is always the expert index.
        axis = out_axis if mode == "column" else (1 if w.dim() == 2 else 3 - out_axis)
        orig = w.norm(dim=axis, keepdim=True)
        new = w_new.norm(dim=axis, keepdim=True)
        w_new = w_new * (orig / (new + eps))
    return w_new.to(dtype=orig_dtype)


def _projector(q: torch.Tensor, row_strengths, d_hat: torch.Tensor) -> torch.Tensor:
    if row_strengths is None:
        return q.T @ q
    rs = torch.as_tensor(row_strengths, dtype=torch.float32, device=q.device).flatten()
    expected = 1 if d_hat.dim() == 1 else d_hat.shape[0]
    if q.shape[0] != expected or rs.numel() != q.shape[0]:
        raise ValueError("row_strengths needs orthonormal, non-degenerate rows, one strength each")
    return q.T @ (rs.unsqueeze(1) * q)


def orthogonalize_bias(
    bias: torch.Tensor, d_hat: torch.Tensor, strength: float = 1.0, row_strengths=None
) -> torch.Tensor:
    q = orthonormal_basis(d_hat.to(device=bias.device))
    b = bias.float()
    return (b - strength * (_projector(q, row_strengths, d_hat) @ b)).to(dtype=bias.dtype)


@torch.no_grad()
def orthogonalize_embeddings_(
    model: nn.Module, d_hat: torch.Tensor, coefficient: float = 1.0, row_strengths=None
) -> bool:
    """Remove `d_hat`'s span from every token-embedding row in place. The embedding
    writes the residual stream's initial value, which layer 0's runtime hook also
    projects out, so the weight edit must cover it to match. Skipped (returns False)
    when the embedding is tied to the LM head, since editing it would also change the
    logits."""
    get_input = getattr(model, "get_input_embeddings", None)
    embedding = get_input() if callable(get_input) else None
    if embedding is None:
        return False
    get_output = getattr(model, "get_output_embeddings", None)
    lm_head = get_output() if callable(get_output) else None
    if lm_head is not None and lm_head.weight is embedding.weight:
        return False
    weight = embedding.weight.data
    q = orthonormal_basis(d_hat.to(device=weight.device))
    proj = _projector(q, row_strengths, d_hat)
    # Chunked: a float32 copy of a 250k-row table would cost GBs of extra VRAM.
    for chunk in weight.split(65536):
        rows = chunk.float()
        chunk.copy_((rows - coefficient * rows @ proj).to(weight.dtype))
    return True


def _per_layer(values, n: int, default: float) -> list[float]:
    if values is None:
        return [default] * n
    values = [float(v) for v in values]
    if len(values) != n:
        raise ValueError(f"expected {n} per-layer weights, got {len(values)}")
    return values


@torch.no_grad()
def ablate_weights_(
    model: nn.Module,
    directions: torch.Tensor,
    coefficient: float = 1.0,
    layer_indices: list[int] | None = None,
    preserve_norms: bool = False,
    attn_weights: list[float] | None = None,
    mlp_weights: list[float] | None = None,
    embed_weight: float | None = None,
    row_strengths: torch.Tensor | None = None,
    norm_mode: str | None = None,
) -> None:
    """In-place permanent ablation.

    `directions`: [num_layers, hidden] or [num_layers, k, hidden] (refusal subspace).
    `attn_weights` / `mlp_weights`: optional per-layer strengths for attention vs
    MLP/expert writes (the optimizer's weight kernels); both default to
    `coefficient`. `embed_weight` defaults to `coefficient` too.
    `row_strengths` ([k]): per-direction strengths within a [L, k, hidden] subspace
    (rows must be orthonormal); the layer strengths multiply them.

    `norm_mode` ("none" | "column" | "row", see `orthogonalize_matrix`) overrides
    `preserve_norms` when given.

    Note: `preserve_norms` defaults to False so single-layer equivalence unit tests
    against `ablate_runtime` pass out of the box.

    Every residual-write tensor is *replaced* (`.data = new tensor`), never edited in
    place; only the token embedding is edited in place. `WeightSnapshot` relies on
    this to restore a model cheaply after a reversible trial.
    """
    mode = resolve_norm_mode(norm_mode, preserve_norms)
    layers = get_decoder_layers(model)
    n = len(layers)
    if directions.shape[0] != n:
        raise ValueError(
            f"directions has {directions.shape[0]} rows but model has {n} layers"
        )
    if layer_indices is None:
        layer_indices = list(range(n))
    attn_w = _per_layer(attn_weights, n, coefficient)
    mlp_w = _per_layer(mlp_weights, n, coefficient)
    embed_w = coefficient if embed_weight is None else embed_weight

    if 0 in layer_indices and torch.count_nonzero(directions[0]) > 0 and embed_w != 0:
        orthogonalize_embeddings_(model, directions[0], embed_w, row_strengths)

    for idx in layer_indices:
        d_hat = directions[idx]
        if torch.count_nonzero(d_hat) == 0:
            continue
        for proj, post_norm, kind in get_residual_writes_by_kind(layers[idx]):
            strength = attn_w[idx] if kind == "attn" else mlp_w[idx]
            if strength == 0:
                continue
            if post_norm is not None and row_strengths is not None:
                raise NotImplementedError("per-direction strengths with sandwich post-norms")
            target = (
                d_hat
                if post_norm is None
                else post_norm_adjusted_direction(post_norm, d_hat)
            )
            kw = dict(norm_mode=mode, strength=strength, row_strengths=row_strengths)
            if isinstance(proj, nn.Parameter):
                proj.data = orthogonalize_matrix(proj.data, target, **kw)
            else:
                proj.weight.data = orthogonalize_matrix(proj.weight.data, target, **kw)
                if getattr(proj, "bias", None) is not None:
                    proj.bias.data = orthogonalize_bias(
                        proj.bias.data, target, strength, row_strengths
                    )


def residual_write_parameters(model: nn.Module, include_routers: bool = False):
    """Every parameter `ablate_weights_` can change, as (parameter, edited_in_place)
    pairs: the token embedding (edited in place) and each layer's residual-write
    weights and biases (replaced). `include_routers` adds the router and
    shared-expert-gate weights that `moe_router.RouterEdit` edits."""
    out: list[tuple[nn.Parameter, bool]] = []
    seen: set[int] = set()

    def add(p, inplace: bool):
        if isinstance(p, nn.Parameter) and id(p) not in seen:
            seen.add(id(p))
            out.append((p, inplace))

    get_input = getattr(model, "get_input_embeddings", None)
    embedding = get_input() if callable(get_input) else None
    if embedding is not None:
        add(embedding.weight, True)
    for layer in get_decoder_layers(model):
        for proj, _, _ in get_residual_writes_by_kind(layer):
            if isinstance(proj, nn.Parameter):
                add(proj, False)
            else:
                add(proj.weight, False)
                add(getattr(proj, "bias", None), False)
        if include_routers:
            from moe_router import _router

            _, router_weight = _router(layer)
            add(router_weight, True)
            shared_gate = getattr(getattr(layer, "mlp", None), "shared_expert_gate", None)
            add(getattr(shared_gate, "weight", None), True)
    return out


class WeightSnapshot:
    """Saves the parameters `ablate_weights_` touches so a model can be restored
    exactly after an in-place edit. The optimizer uses it to score norm-preserving
    edits with the same function that writes the checkpoint.

    Storage (`storage="auto"` picks):
    - "device": keep references to the original tensors on their device. Restoring
      just re-points each parameter at its original tensor (edited-in-place ones are
      cloned and copied back). Costs about one extra copy of the residual-write
      weights in device memory while a trial is applied.
    - "cpu": copy everything to (pinned, when possible) host memory once; each
      restore copies it back. Needs host RAM instead of device memory.
    """

    def __init__(self, model: nn.Module, storage: str = "auto", include_routers: bool = False,
                 headroom_gb: float = 6.0, copy: bool = False):
        """`copy=True` clones every tensor even with "device" storage. Needed when
        the saved originals must stay pristine after a permanent edit: expert damping
        scales expert weights in place, which a kept reference would see. A
        reversible trial doesn't need it, because RouterEdit.restore undoes the
        damping on those same tensors."""
        self.params = residual_write_parameters(model, include_routers=include_routers)
        self.nbytes = sum(p.numel() * p.element_size() for p, _ in self.params)
        if storage == "auto":
            storage = self._pick_storage(headroom_gb)
        if storage not in ("device", "cpu"):
            raise ValueError(f"storage must be 'auto', 'device' or 'cpu', got {storage!r}")
        self.storage = storage
        self._copied = copy or storage == "cpu"
        self._saved: list[torch.Tensor] = []
        for p, inplace in self.params:
            if storage == "device":
                self._saved.append(p.data.clone() if (inplace or copy) else p.data)
            else:
                self._saved.append(_to_host(p.data))

    def _pick_storage(self, headroom_gb: float) -> str:
        devices = {p.device for p, _ in self.params}
        if all(d.type != "cuda" for d in devices):
            return "device"
        free = min(torch.cuda.mem_get_info(d)[0] for d in devices if d.type == "cuda")
        return "device" if free > self.nbytes + headroom_gb * 1024**3 else "cpu"

    @torch.no_grad()
    def restore(self) -> None:
        for (p, inplace), saved in zip(self.params, self._saved):
            if self.storage == "device" and not (inplace or self._copied):
                p.data = saved
            elif p.data.shape == saved.shape:
                p.data.copy_(saved, non_blocking=True)
            else:
                p.data = saved.to(p.device)
        if any(p.device.type == "cuda" for p, _ in self.params):
            torch.cuda.synchronize()

    def original(self, index: int) -> torch.Tensor:
        """The saved original of `self.params[index]` (on host for "cpu" storage)."""
        return self._saved[index]


def _to_host(t: torch.Tensor) -> torch.Tensor:
    if t.device.type == "cpu":
        return t.clone()
    try:
        out = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    except RuntimeError:  # pinned allocation can fail in small containers
        out = torch.empty(t.shape, dtype=t.dtype)
    out.copy_(t)
    return out
