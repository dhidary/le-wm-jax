# Checkpoint loading and state-dict mapping for LeWM JAX port.
import json
from pathlib import Path
from typing import Any

from le_wm_jax.jepa import JEPA
from le_wm_jax.modules import (
    MLP,
    ARPredictor,
    Attention,
    BatchNorm1dEval,
    ConditionalBlock,
    Embedder,
    FeedForward,
    LayerNorm,
    Linear,
    Transformer,
)
from le_wm_jax.ops import as_jax
from le_wm_jax.vit import (
    VIT_SIZES,
    ViTAttention,
    ViTEmbeddings,
    ViTEncoder,
    ViTLayer,
    ViTModel,
    ViTPatchEmbeddings,
    ViTSelfAttention,
)

SAFETENSORS_NAME = "model.safetensors"
JAX_CHECKPOINT_REPO = "DavidHidary/lewm-jax"


def resolve_hf_files(path_or_repo: str | Path, *, revision: str | None = None) -> tuple[Path, Path]:
    path = Path(path_or_repo).expanduser()
    if (path / "config.json").exists() and (path / "weights.pt").exists():
        return path / "config.json", path / "weights.pt"
    if isinstance(path_or_repo, Path) or str(path_or_repo).startswith("/"):
        raise FileNotFoundError(
            f"Expected config.json and weights.pt under local checkpoint directory: {path}"
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Install huggingface_hub or provide a local checkpoint directory."
        ) from exc

    config = hf_hub_download(str(path_or_repo), "config.json", revision=revision)
    weights = hf_hub_download(str(path_or_repo), "weights.pt", revision=revision)
    return Path(config), Path(weights)


def resolve_jax_files(
    path_or_repo: str | Path,
    *,
    revision: str | None = None,
    weights_name: str = SAFETENSORS_NAME,
    subfolder: str | None = None,
) -> tuple[Path, Path]:
    path = Path(path_or_repo).expanduser()
    if subfolder:
        path /= subfolder
    if (path / "config.json").exists() and (path / weights_name).exists():
        return path / "config.json", path / weights_name
    if isinstance(path_or_repo, Path) or str(path_or_repo).startswith("/"):
        raise FileNotFoundError(
            f"Expected config.json and {weights_name} under local checkpoint directory: {path}"
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Install huggingface_hub or provide a local checkpoint directory."
        ) from exc

    config = hf_hub_download(str(path_or_repo), "config.json", revision=revision, subfolder=subfolder)
    weights = hf_hub_download(str(path_or_repo), weights_name, revision=revision, subfolder=subfolder)
    return Path(config), Path(weights)


def load_torch_state_dict(weights_path: str | Path) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Torch is required to read weights.pt checkpoints.") from exc
    return torch.load(weights_path, map_location="cpu", weights_only=False)


def load_safetensors_state_dict(weights_path: str | Path) -> dict[str, Any]:
    try:
        from safetensors.numpy import load_file
    except ImportError as exc:
        raise RuntimeError("safetensors is required to read model.safetensors checkpoints.") from exc
    return load_file(str(weights_path))


def inspect_state_dict(weights_path: str | Path) -> list[tuple[str, tuple[int, ...], str]]:
    sd = load_torch_state_dict(weights_path)
    return [(key, tuple(value.shape), str(value.dtype)) for key, value in sorted(sd.items())]


def _linear_keys(prefix: str, *, bias: bool = True) -> set[str]:
    keys = {f"{prefix}.weight"}
    if bias:
        keys.add(f"{prefix}.bias")
    return keys


def _layernorm_keys(prefix: str) -> set[str]:
    return {f"{prefix}.weight", f"{prefix}.bias"}


def _batchnorm_keys(prefix: str) -> set[str]:
    return {
        f"{prefix}.weight",
        f"{prefix}.bias",
        f"{prefix}.running_mean",
        f"{prefix}.running_var",
        f"{prefix}.num_batches_tracked",
    }


def expected_state_keys(cfg: dict[str, Any]) -> set[str]:
    """Return the exact PyTorch HF state-dict keys consumed by the JAX loader."""
    keys = {
        "encoder.embeddings.cls_token",
        "encoder.embeddings.position_embeddings",
        "encoder.embeddings.patch_embeddings.projection.weight",
        "encoder.embeddings.patch_embeddings.projection.bias",
        "encoder.layernorm.weight",
        "encoder.layernorm.bias",
        "predictor.pos_embedding",
        "action_encoder.patch_embed.weight",
        "action_encoder.patch_embed.bias",
        "action_encoder.embed.0.weight",
        "action_encoder.embed.0.bias",
        "action_encoder.embed.2.weight",
        "action_encoder.embed.2.bias",
    }

    vit_size = VIT_SIZES[cfg["encoder"].get("size", "tiny")]
    for idx in range(vit_size.num_hidden_layers):
        prefix = f"encoder.encoder.layer.{idx}"
        for name in ("query", "key", "value"):
            keys.update(_linear_keys(f"{prefix}.attention.attention.{name}"))
        keys.update(_linear_keys(f"{prefix}.attention.output.dense"))
        keys.update(_linear_keys(f"{prefix}.intermediate.dense"))
        keys.update(_linear_keys(f"{prefix}.output.dense"))
        keys.update(_layernorm_keys(f"{prefix}.layernorm_before"))
        keys.update(_layernorm_keys(f"{prefix}.layernorm_after"))

    pred_cfg = cfg["predictor"]
    transformer = "predictor.transformer"
    input_dim = pred_cfg["input_dim"]
    hidden_dim = pred_cfg["hidden_dim"]
    output_dim = pred_cfg.get("output_dim") or input_dim
    if input_dim != hidden_dim:
        keys.update(_linear_keys(f"{transformer}.input_proj"))
        keys.update(_linear_keys(f"{transformer}.cond_proj"))
    if hidden_dim != output_dim:
        keys.update(_linear_keys(f"{transformer}.output_proj"))
    keys.update(_layernorm_keys(f"{transformer}.norm"))

    for idx in range(pred_cfg["depth"]):
        prefix = f"{transformer}.layers.{idx}"
        keys.update(_linear_keys(f"{prefix}.adaLN_modulation.1"))
        keys.update(_layernorm_keys(f"{prefix}.attn.norm"))
        keys.update(_linear_keys(f"{prefix}.attn.to_qkv", bias=False))
        keys.update(_linear_keys(f"{prefix}.attn.to_out.0"))
        keys.update(_layernorm_keys(f"{prefix}.mlp.net.0"))
        keys.update(_linear_keys(f"{prefix}.mlp.net.1"))
        keys.update(_linear_keys(f"{prefix}.mlp.net.4"))

    for prefix in ("projector", "pred_proj"):
        keys.update(_linear_keys(f"{prefix}.net.0"))
        keys.update(_batchnorm_keys(f"{prefix}.net.1"))
        keys.update(_linear_keys(f"{prefix}.net.3"))

    return keys


def validate_state_dict_keys(sd: dict[str, Any], cfg: dict[str, Any]) -> None:
    expected = expected_state_keys(cfg)
    actual = set(sd)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        message = []
        if missing:
            message.append(f"missing keys: {missing[:20]}")
        if unexpected:
            message.append(f"unexpected keys: {unexpected[:20]}")
        raise ValueError("Unsupported LeWM checkpoint layout; " + "; ".join(message))


def _lin(sd: dict[str, Any], prefix: str, *, bias: bool = True) -> Linear:
    return Linear(as_jax(sd[f"{prefix}.weight"]), as_jax(sd[f"{prefix}.bias"]) if bias else None)


def _ln(
    sd: dict[str, Any],
    prefix: str,
    *,
    eps: float = 1e-5,
    affine: bool = True,
    dim: int | None = None,
) -> LayerNorm:
    if affine:
        return LayerNorm(as_jax(sd[f"{prefix}.weight"]), as_jax(sd[f"{prefix}.bias"]), eps=eps)
    if dim is None:
        raise ValueError("dim is required for non-affine LayerNorm.")
    return LayerNorm(None, None, eps=eps)


def _bn(sd: dict[str, Any], prefix: str) -> BatchNorm1dEval:
    return BatchNorm1dEval(
        as_jax(sd[f"{prefix}.weight"]),
        as_jax(sd[f"{prefix}.bias"]),
        as_jax(sd[f"{prefix}.running_mean"]),
        as_jax(sd[f"{prefix}.running_var"]),
    )


def mlp_from_state_dict(sd: dict[str, Any], prefix: str) -> MLP:
    norm_prefix = f"{prefix}.net.1"
    norm = _bn(sd, norm_prefix) if f"{norm_prefix}.running_mean" in sd else _ln(sd, norm_prefix)
    linear2_prefix = f"{prefix}.net.3" if f"{prefix}.net.3.weight" in sd else f"{prefix}.net.4"
    return MLP(_lin(sd, f"{prefix}.net.0"), norm, _lin(sd, linear2_prefix))


def embedder_from_state_dict(sd: dict[str, Any], prefix: str) -> Embedder:
    return Embedder(
        patch_weight=as_jax(sd[f"{prefix}.patch_embed.weight"]),
        patch_bias=as_jax(sd[f"{prefix}.patch_embed.bias"]),
        linear1=_lin(sd, f"{prefix}.embed.0"),
        linear2=_lin(sd, f"{prefix}.embed.2"),
    )


def feedforward_from_state_dict(sd: dict[str, Any], prefix: str) -> FeedForward:
    return FeedForward(
        norm=_ln(sd, f"{prefix}.net.0"),
        linear1=_lin(sd, f"{prefix}.net.1"),
        linear2=_lin(sd, f"{prefix}.net.4"),
    )


def attention_from_state_dict(
    sd: dict[str, Any],
    prefix: str,
    *,
    heads: int,
    dim_head: int,
) -> Attention:
    to_out = _lin(sd, f"{prefix}.to_out.0") if f"{prefix}.to_out.0.weight" in sd else None
    return Attention(
        norm=_ln(sd, f"{prefix}.norm"),
        to_qkv=_lin(sd, f"{prefix}.to_qkv", bias=False),
        to_out=to_out,
        heads=heads,
        dim_head=dim_head,
        scale=float(dim_head**-0.5),
    )


def conditional_block_from_state_dict(
    sd: dict[str, Any],
    prefix: str,
    *,
    heads: int,
    dim_head: int,
) -> ConditionalBlock:
    return ConditionalBlock(
        attn=attention_from_state_dict(sd, f"{prefix}.attn", heads=heads, dim_head=dim_head),
        mlp=feedforward_from_state_dict(sd, f"{prefix}.mlp"),
        norm1=LayerNorm(None, None, eps=1e-6),
        norm2=LayerNorm(None, None, eps=1e-6),
        ada_linear=_lin(sd, f"{prefix}.adaLN_modulation.1"),
    )


def transformer_from_state_dict(
    sd: dict[str, Any],
    prefix: str,
    cfg: dict[str, Any],
) -> Transformer:
    input_dim = cfg["input_dim"]
    hidden_dim = cfg["hidden_dim"]
    output_dim = cfg.get("output_dim") or input_dim
    input_proj = _lin(sd, f"{prefix}.input_proj") if input_dim != hidden_dim else None
    cond_proj = _lin(sd, f"{prefix}.cond_proj") if input_dim != hidden_dim else None
    output_proj = _lin(sd, f"{prefix}.output_proj") if hidden_dim != output_dim else None
    layers = tuple(
        conditional_block_from_state_dict(
            sd,
            f"{prefix}.layers.{i}",
            heads=cfg["heads"],
            dim_head=cfg.get("dim_head", 64),
        )
        for i in range(cfg["depth"])
    )
    return Transformer(input_proj, cond_proj, output_proj, layers, _ln(sd, f"{prefix}.norm"))


def ar_predictor_from_state_dict(
    sd: dict[str, Any],
    prefix: str,
    cfg: dict[str, Any],
) -> ARPredictor:
    return ARPredictor(
        pos_embedding=as_jax(sd[f"{prefix}.pos_embedding"]),
        transformer=transformer_from_state_dict(sd, f"{prefix}.transformer", cfg),
    )


def vit_from_state_dict(
    sd: dict[str, Any],
    cfg: dict[str, Any],
    prefix: str = "encoder",
) -> ViTModel:
    size = VIT_SIZES[cfg.get("size", "tiny")]
    patch_size = cfg.get("patch_size", 14)
    hidden = size.hidden_size
    head_dim = hidden // size.num_attention_heads
    layers = []
    for i in range(size.num_hidden_layers):
        layer_prefix = f"{prefix}.encoder.layer.{i}"
        self_attn = ViTSelfAttention(
            query=_lin(sd, f"{layer_prefix}.attention.attention.query"),
            key=_lin(sd, f"{layer_prefix}.attention.attention.key"),
            value=_lin(sd, f"{layer_prefix}.attention.attention.value"),
            num_heads=size.num_attention_heads,
            head_dim=head_dim,
            scale=float(head_dim**-0.5),
        )
        layers.append(
            ViTLayer(
                attention=ViTAttention(
                    attention=self_attn,
                    output_dense=_lin(sd, f"{layer_prefix}.attention.output.dense"),
                ),
                intermediate_dense=_lin(sd, f"{layer_prefix}.intermediate.dense"),
                output_dense=_lin(sd, f"{layer_prefix}.output.dense"),
                layernorm_before=_ln(sd, f"{layer_prefix}.layernorm_before", eps=1e-12),
                layernorm_after=_ln(sd, f"{layer_prefix}.layernorm_after", eps=1e-12),
            )
        )

    return ViTModel(
        embeddings=ViTEmbeddings(
            patch_embeddings=ViTPatchEmbeddings(
                weight=as_jax(
                    sd[f"{prefix}.embeddings.patch_embeddings.projection.weight"]
                ),
                bias=as_jax(sd[f"{prefix}.embeddings.patch_embeddings.projection.bias"]),
                patch_size=patch_size,
            ),
            cls_token=as_jax(sd[f"{prefix}.embeddings.cls_token"]),
            position_embeddings=as_jax(sd[f"{prefix}.embeddings.position_embeddings"]),
            patch_size=patch_size,
        ),
        encoder=ViTEncoder(tuple(layers)),
        layernorm=_ln(sd, f"{prefix}.layernorm", eps=1e-12),
    )


def lewm_from_state_dict(sd: dict[str, Any], cfg: dict[str, Any]) -> JEPA:
    validate_state_dict_keys(sd, cfg)
    return JEPA(
        encoder=vit_from_state_dict(sd, cfg["encoder"]),
        predictor=ar_predictor_from_state_dict(sd, "predictor", cfg["predictor"]),
        action_encoder=embedder_from_state_dict(sd, "action_encoder"),
        projector=mlp_from_state_dict(sd, "projector"),
        pred_proj=mlp_from_state_dict(sd, "pred_proj"),
    )


def load_lewm_hf(
    path_or_repo: str | Path = "quentinll/lewm-pusht",
    *,
    revision: str | None = None,
) -> JEPA:
    config_path, weights_path = resolve_hf_files(path_or_repo, revision=revision)
    cfg = json.loads(config_path.read_text())
    sd = load_torch_state_dict(weights_path)
    return lewm_from_state_dict(sd, cfg)


def load_lewm_jax(
    path_or_repo: str | Path = JAX_CHECKPOINT_REPO,
    *,
    revision: str | None = None,
    weights_name: str = SAFETENSORS_NAME,
    subfolder: str | None = None,
) -> JEPA:
    """Load a JAX checkpoint from a Hugging Face repository or local directory."""
    if path_or_repo == JAX_CHECKPOINT_REPO and subfolder is None:
        subfolder = "pusht"
    config_path, weights_path = resolve_jax_files(
        path_or_repo,
        revision=revision,
        weights_name=weights_name,
        subfolder=subfolder,
    )
    cfg = json.loads(config_path.read_text())
    sd = load_safetensors_state_dict(weights_path)
    return lewm_from_state_dict(sd, cfg)
