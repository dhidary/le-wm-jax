# PyTorch-compatible JAX primitives.
import equinox as eqx
import jax
import jax.numpy as jnp

Array = jax.Array


def as_jax(value) -> Array:
    """Convert Torch/NumPy-like values to fp32 JAX arrays."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return jnp.asarray(value, dtype=jnp.float32)


def torch_linear(x: Array, weight: Array, bias: Array | None = None) -> Array:
    y = jnp.matmul(x, jnp.swapaxes(weight, -1, -2))
    return y if bias is None else y + bias


def gelu(x: Array) -> Array:
    return jax.nn.gelu(x, approximate=False)


def silu(x: Array) -> Array:
    return jax.nn.silu(x)


def modulate(x: Array, shift: Array, scale: Array) -> Array:
    return x * (1.0 + scale) + shift


class Linear(eqx.Module):
    weight: Array
    bias: Array | None = None

    def __call__(self, x: Array) -> Array:
        return torch_linear(x, self.weight, self.bias)


class LayerNorm(eqx.Module):
    weight: Array | None
    bias: Array | None
    eps: float = eqx.field(static=True, default=1e-5)

    def __call__(self, x: Array) -> Array:
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.mean(jnp.square(x - mean), axis=-1, keepdims=True)
        y = (x - mean) * jax.lax.rsqrt(var + self.eps)
        if self.weight is not None:
            y = y * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y


class BatchNorm1dEval(eqx.Module):
    weight: Array
    bias: Array
    running_mean: Array
    running_var: Array
    eps: float = eqx.field(static=True, default=1e-5)

    def __call__(self, x: Array) -> Array:
        normalized = (x - self.running_mean) * jax.lax.rsqrt(self.running_var + self.eps)
        return normalized * self.weight + self.bias


def causal_attention(q: Array, k: Array, v: Array, scale: float, causal: bool = True) -> Array:
    logits = jnp.einsum("bhtd,bhsd->bhts", q, k) * scale
    if causal:
        q_len = q.shape[-2]
        k_len = k.shape[-2]
        mask = jnp.tril(jnp.ones((q_len, k_len), dtype=bool))
        logits = jnp.where(
            mask[None, None, :, :],
            logits,
            jnp.array(-jnp.inf, logits.dtype),
        )
    attn = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("bhts,bhsd->bhtd", attn, v)
