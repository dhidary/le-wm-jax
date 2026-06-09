# JAX/Equinox JEPA wrapper for LeWM inference and cost evaluation.
import equinox as eqx
import jax.numpy as jnp

from le_wm_jax.modules import MLP, ARPredictor, Embedder
from le_wm_jax.ops import Array
from le_wm_jax.vit import ViTModel


class JEPA(eqx.Module):
    encoder: ViTModel
    predictor: ARPredictor
    action_encoder: Embedder
    projector: MLP
    pred_proj: MLP

    def encode(self, info: dict[str, Array]):
        info = dict(info)
        pixels = info["pixels"].astype(jnp.float32)
        b = pixels.shape[0]
        pixels = pixels.reshape((b * pixels.shape[1],) + pixels.shape[2:])
        last_hidden = self.encoder(pixels, interpolate_pos_encoding=True)
        pixels_emb = last_hidden[:, 0]
        emb = self.projector(pixels_emb)
        info["emb"] = emb.reshape((b, -1, emb.shape[-1]))
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb: Array, act_emb: Array) -> Array:
        preds = self.predictor(emb, act_emb)
        b, t, d = preds.shape
        preds = self.pred_proj(preds.reshape((b * t, d)))
        return preds.reshape((b, t, preds.shape[-1]))

    def rollout(self, info: dict[str, Array], action_sequence: Array, history_size: int = 3):
        info = dict(info)
        h = info["pixels"].shape[2]
        b, s, t = action_sequence.shape[:3]
        act_0 = action_sequence[:, :, :h]
        act_future = action_sequence[:, :, h:]
        info["action"] = act_0
        n_steps = t - h

        init = {k: v[:, 0] for k, v in info.items() if hasattr(v, "shape")}
        init = self.encode(init)
        emb = jnp.broadcast_to(init["emb"][:, None], (b, s) + init["emb"].shape[1:])
        info["emb"] = emb

        emb = emb.reshape((b * s,) + emb.shape[2:])
        act = act_0.reshape((b * s,) + act_0.shape[2:])
        act_future = act_future.reshape((b * s,) + act_future.shape[2:])

        for step in range(n_steps):
            act_emb = self.action_encoder(act)
            pred_emb = self.predict(emb[:, -history_size:], act_emb[:, -history_size:])[:, -1:]
            emb = jnp.concatenate([emb, pred_emb], axis=1)
            act = jnp.concatenate([act, act_future[:, step : step + 1]], axis=1)

        act_emb = self.action_encoder(act)
        pred_emb = self.predict(emb[:, -history_size:], act_emb[:, -history_size:])[:, -1:]
        emb = jnp.concatenate([emb, pred_emb], axis=1)
        info["predicted_emb"] = emb.reshape((b, s) + emb.shape[1:])
        return info

    def criterion(self, info: dict[str, Array]) -> Array:
        pred_emb = info["predicted_emb"]
        goal_emb = info["goal_emb"]
        while goal_emb.ndim < pred_emb.ndim:
            goal_emb = jnp.expand_dims(goal_emb, axis=-2)
        goal_emb = jnp.broadcast_to(goal_emb[..., -1:, :], pred_emb.shape)
        delta = pred_emb[..., -1:, :] - goal_emb[..., -1:, :]
        return jnp.sum(jnp.square(delta), axis=tuple(range(2, pred_emb.ndim)))

    def get_cost(
        self,
        info: dict[str, Array],
        action_candidates: Array,
        history_size: int = 3,
    ) -> Array:
        info = dict(info)
        goal = {k: v[:, 0] for k, v in info.items() if hasattr(v, "shape")}
        goal["pixels"] = goal["goal"]
        for key in list(info.keys()):
            if key.startswith("goal_"):
                goal[key[len("goal_") :]] = goal.pop(key)
        goal.pop("action", None)
        goal = self.encode(goal)
        info["goal_emb"] = goal["emb"]
        info = self.rollout(info, action_candidates, history_size=history_size)
        return self.criterion(info)
