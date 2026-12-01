"""Plotting and frozen-model extraction helpers for the classification tutorial.

Dataset splits, model settings, pooling choices, probes and comparisons remain
visible in the notebook. Hooks here observe forward passes and are always removed.
"""

import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch
from cycler import cycler

OI = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73",
      "orange": "#E69F00", "sky": "#56B4E9", "pink": "#CC79A7", "grey": "#7F7F7F"}
PUB_CLASS_COLORS = [OI[key] for key in ["blue", "orange", "green", "vermillion", "pink", "sky"]]
PUB_METHOD_COLORS = {"mantis": OI["blue"], "timeee": OI["orange"],
                     "raw": OI["grey"], "chronos": OI["vermillion"],
                     "seasonal": OI["green"], "combined": OI["pink"]}


def configure_plot_style():
    """Apply the tutorial's existing publication style."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "figure.constrained_layout.use": True, "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": True,
        "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=[OI[key] for key in
                                        ["blue", "vermillion", "green", "orange", "pink", "sky", "grey"]]),
    })


def wrap(label, width=36):
    return "\n".join("\n".join(textwrap.wrap(line, width, break_long_words=False))
                     for line in str(label).splitlines())


def pub_text_color(image, value):
    rgba = image.cmap(image.norm(value))
    return "white" if sum(weight * channel for weight, channel in
                         zip((0.299, 0.587, 0.114), rgba[:3])) < 0.5 else "black"


def panel_label(ax, label):
    ax.text(-0.10, 1.03, label, transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="bottom", ha="left")


def finish_figure(fig, name, class_labels=(), save_figs=True, figure_dir=Path("figures") / "classification"):
    """Label, format and optionally export a figure without changing its data."""
    axes = [ax for ax in fig.axes if getattr(ax, "_colorbar", None) is None]
    handles, labels = [], []
    for index, ax in enumerate(axes):
        ax.set_title(wrap(ax.get_title(), 42 if len(axes) <= 2 else 32), fontsize=8.5)
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        ax.tick_params(labelsize=7)
        if ax.images or ax.collections and not ax.lines:
            ax.grid(False)
        for text in ax.texts:
            text.set_fontsize(7)
            if ax.images and text.get_text().lstrip("+-").replace(".", "", 1).isdigit():
                text.set_color(pub_text_color(ax.images[0], float(text.get_text())))
        if len(axes) > 1:
            panel_label(ax, chr(97 + index))
        current_handles, current_labels = ax.get_legend_handles_labels()
        for handle, label in zip(current_handles, current_labels):
            method = next((key for key in PUB_METHOD_COLORS if key in label.lower()), None)
            color = (PUB_CLASS_COLORS[class_labels.index(label)] if label in class_labels
                     else PUB_METHOD_COLORS[method] if method is not None else None)
            if color is not None:
                if hasattr(handle, "patches"):
                    for patch in handle.patches:
                        patch.set_facecolor(color)
                        if "all counters" in label.lower():
                            patch.set_hatch("//")
                elif hasattr(handle, "set_color"):
                    handle.set_color(color)
            if method is not None and hasattr(handle, "set_linestyle") and "all counters" in label.lower():
                handle.set_linestyle("--")
            if label not in labels:
                handles.append(handle)
                labels.append(label)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        locator = ax.xaxis.get_major_locator()
        if isinstance(locator, mdates.AutoDateLocator):
            locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    for legend in list(fig.legends):
        legend.remove()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=min(3, len(labels)))
    if fig._suptitle is not None:
        fig._suptitle.set_text(wrap(fig._suptitle.get_text(), 100))
        fig._suptitle.set_fontsize(8.5)
    if save_figs:
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_dir / f"{name}.pdf")
        fig.savefig(figure_dir / f"{name}.png", dpi=300)
    plt.show()


@torch.no_grad()
def mantis_layer_embeddings(network, X, device, batch_size=32):
    """Mean-pool all tokens per channel at each stage, then concatenate channels."""
    if X.shape[-1] % network.num_patches:
        raise ValueError("Native sequence length must be divisible by the number of patches")
    layers = network.transf_unit.transformer.layers
    names = ["Conv + stats", "Tokenizer + CLS"] + [f"Block {i + 1}" for i in range(len(layers))]
    chunks = {name: [] for name in names}
    captured = {}

    def capture_components(module, inputs, output):
        captured["Conv + stats"] = inputs[0].mean(dim=1).detach().cpu()

    def capture_first_input(module, inputs):
        captured["Tokenizer + CLS"] = inputs[0].mean(dim=(1, 2)).detach().cpu()

    def capture_block(name):
        def hook(module, inputs, output):
            captured[name] = output.mean(dim=(1, 2)).detach().cpu()
        return hook

    handles = []
    try:
        handles.append(network.tokgen_unit.linear_encoder.register_forward_hook(capture_components))
        handles.append(layers[0].register_forward_pre_hook(capture_first_input))
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(capture_block(f"Block {i + 1}")))
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size]
            captured.clear()
            x = torch.from_numpy(batch).reshape(-1, 1, X.shape[-1]).to(device)
            cls, patch_mean = network(x).chunk(2, dim=1)
            expected = (cls + network.num_patches * patch_mean) / (network.num_patches + 1)
            torch.testing.assert_close(captured[names[-1]], expected.cpu(), rtol=1e-4, atol=1e-5)
            for name in names:
                chunks[name].append(captured[name].reshape(len(batch), -1).numpy())
    finally:
        for handle in handles:
            handle.remove()
    return {"Raw samples": X.reshape(len(X), -1),
            **{name: np.concatenate(chunks[name]) for name in names}}


def timee_predict_batched(classifier, X_support, y_support, X_query, batch_size=32):
    """Use the public prediction API with unchanged support and query grouping."""
    predictions, probabilities = [], []
    for start in range(0, len(X_query), batch_size):
        batch_predictions, batch_probabilities = classifier.predict(
            X_support, y_support, X_query[start:start + batch_size])
        predictions.append(batch_predictions)
        probabilities.append(batch_probabilities)
        if (start // batch_size + 1) % 20 == 0:
            print(f"Classified {min(start + batch_size, len(X_query))}/{len(X_query)} test examples")
    return np.concatenate(predictions), np.concatenate(probabilities)


def timee_query_embeddings(classifier, X_context, y_context, X_query, batch_size=32):
    """Return concatenated per-channel decoder-input features for unlabeled queries."""
    model = classifier._model  # TimeEE has no public embedding interface.
    _, encoded_context = np.unique(y_context, return_inverse=True)
    features = []
    captured = {}

    def save_embedding(module, inputs, output):
        captured["embedding"] = output.detach().cpu()

    hook = model.decoder_mlp_ln.register_forward_hook(save_embedding)
    try:
        with torch.inference_mode():
            for start in range(0, len(X_query), batch_size):
                batch = X_query[start:start + batch_size]
                targets = np.concatenate([encoded_context, np.zeros(len(batch), dtype=np.int64)])
                targets = torch.from_numpy(targets).to(classifier.device).unsqueeze(0)
                channel_features = []
                for channel in range(X_context.shape[1]):
                    series = np.concatenate([X_context[:, channel], batch[:, channel]], axis=0)
                    inputs = torch.from_numpy(series).to(classifier.device).unsqueeze(0)
                    captured.clear()
                    model(x=inputs, y=targets, eval_pos=len(X_context))
                    channel_features.append(captured["embedding"].squeeze(0).numpy())
                features.append(np.concatenate(channel_features, axis=1))
                if (start // batch_size + 1) % 20 == 0:
                    print(f"Embedded {min(start + batch_size, len(X_query))}/{len(X_query)} queries")
    finally:
        hook.remove()
    return np.concatenate(features, axis=0)


@torch.no_grad()
def chronos_har_embeddings(pipeline, X, batch_size=8):
    """Pool context patches per channel, with group attention confined to each window."""
    model = pipeline.model
    config = model.chronos_config
    if model.training:
        raise ValueError("Chronos-2 must be in eval mode")
    if X.ndim != 3 or min(X.shape) == 0 or not np.isfinite(X).all():
        raise ValueError("Expected finite, nonempty (windows, channels, time) data")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if config.input_patch_size != config.input_patch_stride or X.shape[-1] % config.input_patch_size:
        raise ValueError("This HAR pooling requires complete, nonoverlapping input patches")
    if X.shape[-1] > pipeline.model_context_length:
        raise ValueError("HAR context exceeds Chronos-2 context length")
    blocks = model.encoder.block
    depths = sorted({max(0, len(blocks) // 3 - 1), max(0, 2 * len(blocks) // 3 - 1), len(blocks) - 1})
    patch_count = X.shape[-1] // config.input_patch_size
    stages = {f"Block {depth + 1}": [] for depth in depths}
    stages["Final encoder"] = []
    captured = {}
    handles = []

    def capture_depth(name):
        def capture(_module, _inputs, output):
            captured[name] = output[0][:, :patch_count].float().mean(dim=1).cpu()
        return capture

    try:
        for depth in depths:
            handles.append(blocks[depth].register_forward_hook(capture_depth(f"Block {depth + 1}")))
        for start in range(0, len(X), batch_size):
            batch = X[start:start + batch_size]
            windows, channels, length = batch.shape
            context = torch.as_tensor(batch, dtype=torch.float32, device=model.device).reshape(-1, length)
            # Share information between sensors in one window, never between windows.
            groups = torch.arange(windows, device=model.device).repeat_interleave(channels)
            captured.clear()
            encoded, _, _, observed_patch_count = model.encode(context=context, group_ids=groups)
            if observed_patch_count != patch_count:
                raise RuntimeError("Chronos-2 patch layout changed; refusing to pool special tokens")
            captured["Final encoder"] = encoded.last_hidden_state[:, :patch_count].float().mean(dim=1).cpu()
            for name in stages:
                stages[name].append(captured[name].reshape(windows, -1).numpy())
    finally:
        for handle in handles:
            handle.remove()
    result = {name: np.concatenate(chunks) for name, chunks in stages.items()}
    if not all(np.isfinite(features).all() for features in result.values()):
        raise FloatingPointError("Non-finite Chronos-2 embeddings")
    return result


def capture_mantis_attention(network, x):
    """Reconstruct every layer's attention and verify it against the actual output."""
    layers = network.transf_unit.transformer.layers
    attentions, errors = {}, []

    def capture_attention(layer_index):
        def capture(module, inputs, output):
            normalized = inputs[0]
            q, k, v = module.get_qkv(module.rearrange_inputs(normalized))
            q, k, v, _ = module.positional_embedding(q, k, v)
            weights = torch.softmax(q @ k.transpose(-2, -1) / module.head_dim ** 0.5, dim=-1)
            reconstructed = module.wO(module.rearrange_output(weights @ v, *normalized.shape[:3]))
            torch.testing.assert_close(reconstructed, output, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))
            if not torch.isfinite(weights).all():
                raise FloatingPointError("Non-finite attention probabilities")
            attentions[layer_index] = weights[0].detach().cpu().numpy()
            errors.append(float((reconstructed - output).abs().max()))
        return capture

    handles = []
    try:
        for index, layer in enumerate(layers):
            handles.append(layer.attention.register_forward_hook(capture_attention(index)))
        with torch.no_grad():
            network(x)
    finally:
        for handle in handles:
            handle.remove()
    return attentions, errors


@torch.no_grad()
def capture_mantis_patch_attention(network, X, channel, layer_index, device, batch_size=32):
    """Capture patch-only attention for one channel, checking output reconstruction."""
    if network.training or network.return_transf_layer != -1 or network.pre_training:
        raise ValueError("Head diagnostics require the full eval-mode encoder without a projection head")
    if X.shape[-1] % network.num_patches:
        raise ValueError("Native length must be divisible by the number of patches")
    layers = network.transf_unit.transformer.layers
    if not 0 <= layer_index < len(layers):
        raise ValueError("Select a zero-based transformer block index")
    attention = layers[layer_index].attention
    chunks = []
    errors = []

    def capture(module, inputs, output):
        normalized = inputs[0]
        q, k, v = module.get_qkv(module.rearrange_inputs(normalized))
        q, k, v, _ = module.positional_embedding(q, k, v)
        weights = torch.softmax(q @ k.transpose(-2, -1) / module.head_dim ** 0.5, dim=-1)
        mixed = weights @ v
        reconstructed = module.wO(module.rearrange_output(mixed, *normalized.shape[:3]))
        torch.testing.assert_close(reconstructed, output, rtol=1e-4, atol=1e-5)
        errors.append(float((reconstructed - output).abs().max()))
        # CLS is the final token; the overlays color time patches only.
        chunks.append(weights[:, :, :-1, :-1].cpu().numpy())

    handle = attention.register_forward_hook(capture)
    try:
        for start in range(0, len(X), batch_size):
            network(torch.from_numpy(X[start:start + batch_size, channel:channel + 1]).to(device))
    finally:
        handle.remove()
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite patch attention")
    print("Largest attention-output reconstruction error:", max(errors))
    return result


def signal_patch_slopes(signal, num_patches):
    """Return each patch's least-squares slope for a HAR signal sampled at 50 Hz."""
    patches = signal.astype(np.float64).reshape(num_patches, -1)
    if patches.shape[-1] < 3:
        raise ValueError("Slope diagnostics need at least three samples per patch")
    time = (np.arange(patches.shape[-1]) - (patches.shape[-1] - 1) / 2) / 50
    return (patches * time).sum(-1) / (time ** 2).sum()
