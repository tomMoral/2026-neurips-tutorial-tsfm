"""Exact, read-only diagnostics for the released univariate TimeEE model."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from timee.model.model import TimeeModel


@dataclass
class TimeeEpisode:
    features: dict[str, torch.Tensor]
    logits: torch.Tensor
    attention: dict[str, torch.Tensor] = field(default_factory=dict)
    masks: dict[str, torch.Tensor] = field(default_factory=dict)
    max_attention_error: float = 0.0


@torch.no_grad()
def tokenize_timee(
    model: TimeeModel, x: torch.Tensor, y: torch.Tensor, n_support: int
) -> dict[str, torch.Tensor]:
    """Reconstruct finite, complete-patch inputs, including both statistics paths."""
    if model.training:
        raise ValueError("TimeEE diagnostics require eval mode")
    if x.ndim != 3 or x.shape[0] != 1 or not torch.isfinite(x).all():
        raise ValueError("Expected one finite (1, series, time) episode")
    if not 1 < n_support < x.shape[1] or y.shape != x.shape[:2]:
        raise ValueError("Expected at least two support series, queries, and matching labels")
    if x.shape[-1] % model.patch_size or model.patch_stride != model.patch_size:
        raise ValueError("Walkthrough requires complete non-overlapping patches")

    loc = x.mean(-1, keepdim=True)
    scale = ((x - loc).square().mean(-1, keepdim=True)).sqrt()
    scale = torch.where(scale == 0, model.instance_norm_sequence.eps, scale)
    instance = torch.arcsinh((x - loc) / scale)
    support_loc = instance[:, :n_support].mean(1, keepdim=True)
    support_scale = (instance[:, :n_support] - support_loc).square().mean(1, keepdim=True).sqrt()
    support_scale = torch.where(support_scale == 0, model.instance_norm_series.eps, support_scale)
    cross = (instance - support_loc) / support_scale
    patches = cross.unfold(-1, model.patch_size, model.patch_stride)

    raw_patches = x.unfold(-1, model.patch_size, model.patch_stride)
    raw_mean = raw_patches.mean(-1, keepdim=True)
    raw_std = (raw_patches - raw_mean).square().mean(-1, keepdim=True).sqrt()
    patch_stats = torch.arcsinh(torch.cat([raw_mean, raw_std], dim=-1))
    patch_stats = (patch_stats - patch_stats.mean(2, keepdim=True)) / patch_stats.std(
        2, correction=0, keepdim=True).clamp(min=1e-5)
    series_stats = torch.arcsinh(torch.cat([loc, ((x - loc).square().mean(-1, keepdim=True)).sqrt()], -1))
    series_stats = ((series_stats - series_stats.mean(1, keepdim=True)) /
                    series_stats.std(1, correction=1, keepdim=True).clamp(min=1e-5)).unsqueeze(2)

    projected = model.patch_encoder(patches)
    tokens = projected + model.patch_stats_projection(patch_stats)
    tokens = tokens + model.series_stats_projection(series_stats.expand(-1, -1, patches.shape[2], -1))
    conditioned = tokens.clone()
    conditioned[:, :n_support] += model.class_embedding_for_patches(y[:, :n_support], n_support).unsqueeze(2)
    with_cls = torch.cat([model.cls_tokens(1, x.shape[1]), conditioned], dim=2)
    return {
        "Raw": x, "Instance + arcsinh": instance, "Cross normalized": cross,
        "Patches": patches, "Patch stats": patch_stats, "Series stats": series_stats,
        "Linear patches": projected, "Tokens before labels": tokens,
        "Tokens with labels": conditioned, "Input tokens": with_cls,
    }


@torch.no_grad()
def capture_timee_episode(
    model: TimeeModel, x: torch.Tensor, y: torch.Tensor, n_support: int, *,
    attention: bool = False, all_attention_layers: bool = False, include_support: bool = False,
) -> TimeeEpisode:
    """Capture query features, optionally support CLS features and attention outputs."""
    if all_attention_layers and not attention:
        raise ValueError("Capturing all attention layers requires attention=True")
    tokens = tokenize_timee(model, x, y, n_support)
    n_series = x.shape[1]
    n_tokens = tokens["Input tokens"].shape[2]
    n_cls = model.num_cls_tokens
    result = TimeeEpisode(features={"Raw samples": x[0, n_support:].detach().cpu()},
                          logits=torch.empty(0))
    handles = []

    def save_patches(name, vertical=False):
        def hook(module, args, kwargs, output):
            values = output.reshape(1, n_tokens, n_series, model.d_model).transpose(1, 2) if vertical else (
                output.reshape(1, n_series, n_tokens, model.d_model))
            result.features[name] = values[0, n_support:, n_cls:].mean(1).detach().cpu()
        return hook

    def check_tokens(module, args, kwargs):
        actual = kwargs["x"].reshape_as(tokens["Input tokens"])
        torch.testing.assert_close(actual, tokens["Input tokens"], atol=1e-5, rtol=1e-4)
        result.features["Patch tokens"] = actual[0, n_support:, n_cls:].mean(1).detach().cpu()

    def save_series(name, compressed=False, query_only=False):
        def hook(module, args, kwargs, output):
            values = output.flatten(-2, -1) if compressed else output
            result.features[name] = (values[0] if query_only else values[0, n_support:]).detach().cpu()
            if include_support and name == "Compressed CLS":
                result.features["Support compressed CLS"] = values[0, :n_support].detach().cpu()
        return hook

    def save_attention(name):
        def hook(module, args, kwargs, output):
            values = kwargs["x"] if "x" in kwargs else args[0]
            mask = kwargs["attention_mask"] if "attention_mask" in kwargs else args[1]
            position_ids = kwargs.get("position_ids", args[2] if len(args) > 2 else None)
            q = module._split_heads(module.q(values))
            k = module._split_heads(module.k(values))
            v = module._split_heads(module.v(values))
            if module.use_rope:
                cos, sin = module.rope(values, position_ids)
                prefix = q.shape[2] - position_ids.shape[1]
                q_patch, k_patch = module.rope.apply_rotary_pos_emb(
                    q[:, :, prefix:], k[:, :, prefix:], cos, sin)
                q = torch.cat([q[:, :, :prefix], q_patch], dim=2)
                k = torch.cat([k[:, :, :prefix], k_patch], dim=2)
            # The released MHA explicitly uses SDPA scale=1.0, not 1/sqrt(d).
            weights = (q @ k.transpose(-2, -1)).masked_fill(~mask[:, None], -torch.inf).softmax(-1)
            reconstructed = module.o(module._combine_heads(weights @ v))
            torch.testing.assert_close(reconstructed, output, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
            result.max_attention_error = max(
                result.max_attention_error, float((reconstructed - output).abs().max()))
            result.attention[name] = weights.detach().cpu()
            result.masks[name] = mask.detach().cpu()
        return hook

    try:
        handles.append(model.encoder_horizontal[0].register_forward_pre_hook(check_tokens, with_kwargs=True))
        for module, hook in [
            (model.encoder_horizontal[-1], save_patches("Temporal encoder")),
            (model.encoder_vertical[-1], save_patches("Cross-series encoder", vertical=True)),
            (model.cls_tokens_ln, save_series("Compressed CLS", compressed=True)),
            (model.icl_block[0], save_series("ICL block 1")),
            (model.decoder_mlp_ln, save_series("Decoder input", query_only=True)),
        ]:
            handles.append(module.register_forward_hook(hook, with_kwargs=True))
        if attention:
            for name, module in [
                ("Temporal", model.encoder_horizontal[0].mha),
                ("Cross-series", model.encoder_vertical[0].mha),
                ("Compression", model.last_horizontal_encoder.mha),
                ("ICL", model.icl_block[0].mha),
            ]:
                handles.append(module.register_forward_hook(save_attention(name), with_kwargs=True))
            if all_attention_layers:
                for name, layers in [("Temporal", model.encoder_horizontal),
                                     ("Cross-series", model.encoder_vertical)]:
                    for index, layer in enumerate(layers[1:], 2):
                        handles.append(layer.mha.register_forward_hook(
                            save_attention(f"{name} {index}"), with_kwargs=True))
        result.logits = model(x=x, y=y, eval_pos=n_support).detach().cpu()
    finally:
        for handle in handles:
            handle.remove()
    return result


def attention_rollout(attention: torch.Tensor) -> torch.Tensor:
    """Approximate residual-aware routing from (layers, groups, heads, nodes, nodes)."""
    if (attention.ndim != 5 or any(size == 0 for size in attention.shape)
            or attention.shape[-2] != attention.shape[-1]
            or not torch.is_floating_point(attention)
            or not torch.isfinite(attention).all() or (attention < 0).any()):
        raise ValueError("Expected finite nonnegative square attention matrices for all layers")
    if not torch.allclose(attention.sum(-1), torch.ones_like(attention[..., 0]), atol=1e-5, rtol=1e-5):
        raise ValueError("Attention rows must sum to one")
    identity = torch.eye(attention.shape[-1], dtype=attention.dtype, device=attention.device)
    mixed = (attention.mean(dim=2) + identity) / 2
    rollout = identity.expand(attention.shape[1], -1, -1)
    for layer in mixed:
        rollout = layer @ rollout
    return rollout


@torch.no_grad()
def capture_timee_label_intervention(
    model: TimeeModel,
    x: torch.Tensor,
    y: torch.Tensor,
    n_support: int,
    replacement_labels: torch.Tensor | None,
    *,
    patch_labels: bool = False,
    icl_labels: bool = False,
) -> TimeeEpisode:
    """Replace or zero support-label lookups at selected stages without modifying weights."""
    if not (patch_labels or icl_labels):
        raise ValueError("Select at least one label injection to intervene on")
    if replacement_labels is not None:
        if replacement_labels.shape != y[:, :n_support].shape:
            raise ValueError("Replacement labels must match the support-label shape")
        if replacement_labels.dtype != torch.long or replacement_labels.device != y.device:
            raise ValueError("Replacement labels must be long integers on the label device")
    modules = []
    if patch_labels:
        modules.append(model.class_embedding_for_patches)
    if icl_labels:
        modules.append(model.class_embedding_icl)
    if replacement_labels is not None and any(
        (replacement_labels < 0).any().item() or
        (replacement_labels >= module.num_embeddings).any().item() for module in modules
    ):
        raise ValueError("Replacement label is outside the embedding table")
    def replace_lookup(module, args, output):
        if replacement_labels is None:
            return torch.zeros_like(output)
        replacement = F.embedding(replacement_labels, module.weight)
        if replacement.shape != output.shape:
            raise ValueError("Unexpected class-embedding output shape")
        return replacement

    handles = []
    try:
        for module in modules:
            handles.append(module.register_forward_hook(replace_lookup))
        return capture_timee_episode(model, x, y, n_support)
    finally:
        for handle in handles:
            handle.remove()
