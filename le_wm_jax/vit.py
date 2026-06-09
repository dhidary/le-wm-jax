# JAX/Equinox ViT encoder matching the released LeWM checkpoints.
import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from le_wm_jax.ops import Array, LayerNorm, Linear, gelu


@dataclass(frozen=True)
class ViTSize:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int


VIT_SIZES = {
    "tiny": ViTSize(192, 12, 3, 768),
    "small": ViTSize(384, 12, 6, 1536),
    "base": ViTSize(768, 12, 12, 3072),
}


class ViTPatchEmbeddings(eqx.Module):
    weight: Array
    bias: Array
    patch_size: int = eqx.field(static=True)

    def __call__(self, pixels: Array) -> Array:
        y = jax.lax.conv_general_dilated(
            pixels,
            self.weight,
            window_strides=(self.patch_size, self.patch_size),
            padding="VALID",
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )
        y = y + self.bias[None, :, None, None]
        return y.transpose(0, 2, 3, 1).reshape(
            pixels.shape[0],
            -1,
            self.weight.shape[0],
        )


class ViTEmbeddings(eqx.Module):
    patch_embeddings: ViTPatchEmbeddings
    cls_token: Array
    position_embeddings: Array
    patch_size: int = eqx.field(static=True)

    def interpolate_pos_encoding(self, embeddings: Array, height: int, width: int) -> Array:
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embeddings.shape[1] - 1
        if num_patches == num_positions and height == width:
            return self.position_embeddings

        class_pos_embed = self.position_embeddings[:, :1]
        patch_pos_embed = self.position_embeddings[:, 1:]
        dim = embeddings.shape[-1]
        old = int(math.sqrt(num_positions))
        new_h = height // self.patch_size
        new_w = width // self.patch_size
        patch_pos_embed = patch_pos_embed.reshape(1, old, old, dim).transpose(0, 3, 1, 2)
        patch_pos_embed = jax.image.resize(
            patch_pos_embed,
            (1, dim, new_h, new_w),
            method="bicubic",
            antialias=False,
        )
        patch_pos_embed = patch_pos_embed.transpose(0, 2, 3, 1).reshape(1, new_h * new_w, dim)
        return jnp.concatenate([class_pos_embed, patch_pos_embed], axis=1)

    def __call__(self, pixels: Array, *, interpolate_pos_encoding: bool = True) -> Array:
        height, width = pixels.shape[-2:]
        patch_embeddings = self.patch_embeddings(pixels)
        cls_tokens = jnp.broadcast_to(
            self.cls_token,
            (pixels.shape[0], 1, self.cls_token.shape[-1]),
        )
        embeddings = jnp.concatenate([cls_tokens, patch_embeddings], axis=1)
        if interpolate_pos_encoding:
            pos = self.interpolate_pos_encoding(embeddings, height, width)
        else:
            pos = self.position_embeddings
        return embeddings + pos


class ViTSelfAttention(eqx.Module):
    query: Linear
    key: Linear
    value: Linear
    num_heads: int = eqx.field(static=True)
    head_dim: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)

    def __call__(self, hidden_states: Array) -> Array:
        b, t, _ = hidden_states.shape
        q = self.query(hidden_states).reshape(b, t, self.num_heads, self.head_dim)
        k = self.key(hidden_states).reshape(b, t, self.num_heads, self.head_dim)
        v = self.value(hidden_states).reshape(b, t, self.num_heads, self.head_dim)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        scores = jnp.einsum("bhtd,bhsd->bhts", q, k) * self.scale
        probs = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum("bhts,bhsd->bhtd", probs, v)
        return out.transpose(0, 2, 1, 3).reshape(b, t, self.num_heads * self.head_dim)


class ViTAttention(eqx.Module):
    attention: ViTSelfAttention
    output_dense: Linear

    def __call__(self, hidden_states: Array) -> Array:
        return self.output_dense(self.attention(hidden_states))


class ViTLayer(eqx.Module):
    attention: ViTAttention
    intermediate_dense: Linear
    output_dense: Linear
    layernorm_before: LayerNorm
    layernorm_after: LayerNorm

    def __call__(self, hidden_states: Array) -> Array:
        residual = hidden_states
        hidden_states = self.layernorm_before(hidden_states)
        hidden_states = self.attention(hidden_states)
        hidden_states = hidden_states + residual
        residual = hidden_states
        hidden_states = self.layernorm_after(hidden_states)
        hidden_states = gelu(self.intermediate_dense(hidden_states))
        hidden_states = self.output_dense(hidden_states)
        return hidden_states + residual


class ViTEncoder(eqx.Module):
    layers: tuple[ViTLayer, ...]

    def __call__(self, hidden_states: Array) -> Array:
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states


class ViTModel(eqx.Module):
    embeddings: ViTEmbeddings
    encoder: ViTEncoder
    layernorm: LayerNorm

    def __call__(
        self,
        pixels: Array,
        *,
        interpolate_pos_encoding: bool = True,
    ) -> Array:
        hidden_states = self.embeddings(pixels, interpolate_pos_encoding=interpolate_pos_encoding)
        hidden_states = self.encoder(hidden_states)
        hidden_states = self.layernorm(hidden_states)
        return hidden_states
