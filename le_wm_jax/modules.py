# JAX/Equinox neural network blocks used by the LeWM port.
import equinox as eqx
import jax
import jax.numpy as jnp

from le_wm_jax.ops import (
    Array,
    BatchNorm1dEval,
    LayerNorm,
    Linear,
    causal_attention,
    gelu,
    modulate,
    silu,
)


class SIGReg(eqx.Module):
    """Sketch Isotropic Gaussian Regularizer."""

    t: Array
    phi: Array
    weights: Array
    num_proj: int = eqx.field(static=True)

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        self.num_proj = num_proj
        t = jnp.linspace(0, 3, knots, dtype=jnp.float32)
        dt = 3 / (knots - 1)
        weights = jnp.full((knots,), 2 * dt, dtype=jnp.float32)
        weights = weights.at[jnp.array([0, knots - 1])].set(dt)
        window = jnp.exp(-(t**2) / 2.0)
        self.t = t
        self.phi = window
        self.weights = weights * window

    def __call__(self, proj: Array, projection_matrix: Array | None = None, *, key=None) -> Array:
        if projection_matrix is None:
            if key is None:
                raise ValueError("SIGReg needs either projection_matrix or key.")
            projection_matrix = jax.random.normal(key, (proj.shape[-1], self.num_proj))
            projection_matrix = projection_matrix / jnp.linalg.norm(
                projection_matrix,
                axis=0,
                keepdims=True,
            )
        x_t = (proj @ projection_matrix)[..., None] * self.t
        err = (jnp.cos(x_t).mean(axis=-3) - self.phi) ** 2
        err = err + jnp.sin(x_t).mean(axis=-3) ** 2
        statistic = (err @ self.weights) * proj.shape[-2]
        return statistic.mean()


class FeedForward(eqx.Module):
    norm: LayerNorm
    linear1: Linear
    linear2: Linear

    def __call__(self, x: Array) -> Array:
        x = self.norm(x)
        x = gelu(self.linear1(x))
        return self.linear2(x)


class Attention(eqx.Module):
    norm: LayerNorm
    to_qkv: Linear
    to_out: Linear | None
    heads: int = eqx.field(static=True)
    dim_head: int = eqx.field(static=True)
    scale: float = eqx.field(static=True)

    def __call__(self, x: Array, causal: bool = True) -> Array:
        x = self.norm(x)
        qkv = self.to_qkv(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)
        q = q.reshape(q.shape[0], q.shape[1], self.heads, self.dim_head)
        k = k.reshape(k.shape[0], k.shape[1], self.heads, self.dim_head)
        v = v.reshape(v.shape[0], v.shape[1], self.heads, self.dim_head)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        out = causal_attention(q, k, v, self.scale, causal=causal)
        out = out.transpose(0, 2, 1, 3)
        out = out.reshape(x.shape[0], x.shape[1], self.heads * self.dim_head)
        return out if self.to_out is None else self.to_out(out)


class ConditionalBlock(eqx.Module):
    attn: Attention
    mlp: FeedForward
    norm1: LayerNorm
    norm2: LayerNorm
    ada_linear: Linear

    def __call__(self, x: Array, c: Array) -> Array:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = jnp.split(
            self.ada_linear(silu(c)), 6, axis=-1
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Block(eqx.Module):
    attn: Attention
    mlp: FeedForward
    norm1: LayerNorm
    norm2: LayerNorm

    def __call__(self, x: Array) -> Array:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(eqx.Module):
    input_proj: Linear | None
    cond_proj: Linear | None
    output_proj: Linear | None
    layers: tuple[Block | ConditionalBlock, ...]
    norm: LayerNorm

    def __call__(self, x: Array, c: Array | None = None) -> Array:
        if self.input_proj is not None:
            x = self.input_proj(x)
        if c is not None and self.cond_proj is not None:
            c = self.cond_proj(c)
        for block in self.layers:
            if isinstance(block, ConditionalBlock):
                if c is None:
                    raise ValueError("ConditionalBlock requires conditioning input.")
                x = block(x, c)
            else:
                x = block(x)
        x = self.norm(x)
        return x if self.output_proj is None else self.output_proj(x)


class Embedder(eqx.Module):
    patch_weight: Array
    patch_bias: Array
    linear1: Linear
    linear2: Linear

    def __call__(self, x: Array) -> Array:
        x = x.astype(jnp.float32)
        x = jnp.einsum("bti,oi->bto", x, self.patch_weight[:, :, 0]) + self.patch_bias
        x = silu(self.linear1(x))
        return self.linear2(x)


class MLP(eqx.Module):
    linear1: Linear
    norm: BatchNorm1dEval | LayerNorm | None
    linear2: Linear

    def __call__(self, x: Array) -> Array:
        x = self.linear1(x)
        if self.norm is not None:
            x = self.norm(x)
        x = gelu(x)
        return self.linear2(x)


class ARPredictor(eqx.Module):
    pos_embedding: Array
    transformer: Transformer

    def __call__(self, x: Array, c: Array) -> Array:
        t = x.shape[1]
        x = x + self.pos_embedding[:, :t]
        return self.transformer(x, c)
