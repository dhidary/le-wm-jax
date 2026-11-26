# PyTorch-vs-JAX parity runner for released LeWM checkpoints.
import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from PIL import Image
from transformers import ViTConfig, ViTModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from le_wm_jax.checkpoint import load_lewm_hf, load_lewm_jax, resolve_hf_files
from le_wm_jax.ops import as_jax
from le_wm_jax.vit import VIT_SIZES


DEFAULT_TASKS = {
    "pusht": {
        "checkpoint": "quentinll/lewm-pusht",
        "dataset": ".data/pusht/pusht_expert_train.h5",
        "raw_action_dim": 2,
        "h5_candidates": ("pusht_expert_train.h5",),
    },
    "cube": {
        "checkpoint": "quentinll/lewm-cube",
        "dataset": ".data/cube/cube_single_expert.h5",
        "raw_action_dim": 5,
        "h5_candidates": ("cube_single_expert.h5", "ogbench/cube_single_expert.h5"),
    },
    "tworoom": {
        "checkpoint": "quentinll/lewm-tworooms",
        "dataset": ".data/tworoom/tworoom.h5",
        "raw_action_dim": 2,
        "h5_candidates": ("tworoom.h5",),
    },
    "reacher": {
        "checkpoint": "quentinll/lewm-reacher",
        "dataset": ".data/reacher/reacher.h5",
        "raw_action_dim": 2,
        "h5_candidates": ("reacher.h5",),
    },
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HISTORY_SIZE = 3
HORIZON = 5
ACTION_BLOCK = 5
GOAL_OFFSET_STEPS = 25
FAKE_SEED = 900


def _torch_reference_path() -> Path:
    return Path(__file__).resolve().parent


def _add_torch_reference_to_path() -> None:
    root = _torch_reference_path()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def _constructor_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in cfg.items() if not key.startswith("_")}


def _remap_transformers_vit_keys_for_installed_version(sd: dict[str, Any]) -> dict[str, Any]:
    remapped = {}
    replacements = [
        (".encoder.layer.", ".layers."),
        (".attention.attention.query.", ".attention.q_proj."),
        (".attention.attention.key.", ".attention.k_proj."),
        (".attention.attention.value.", ".attention.v_proj."),
        (".attention.output.dense.", ".attention.o_proj."),
        (".intermediate.dense.", ".mlp.fc1."),
        (".output.dense.", ".mlp.fc2."),
    ]
    for key, value in sd.items():
        new_key = key
        if key.startswith("encoder."):
            for old, new in replacements:
                new_key = new_key.replace(old, new)
        remapped[new_key] = value
    return remapped


def load_torch_lewm_from_hf(path_or_repo: str | Path, *, revision: str | None = None):
    _add_torch_reference_to_path()
    from jepa import JEPA  # type: ignore
    from module import MLP, ARPredictor, Embedder  # type: ignore

    config_path, weights_path = resolve_hf_files(path_or_repo, revision=revision)
    cfg: dict[str, Any] = json.loads(config_path.read_text())
    size = VIT_SIZES[cfg["encoder"].get("size", "tiny")]
    encoder_cfg = ViTConfig(
        image_size=cfg["encoder"].get("image_size", 224),
        patch_size=cfg["encoder"].get("patch_size", 14),
        num_channels=3,
        hidden_size=size.hidden_size,
        num_hidden_layers=size.num_hidden_layers,
        num_attention_heads=size.num_attention_heads,
        intermediate_size=size.intermediate_size,
        qkv_bias=True,
        layer_norm_eps=1e-12,
        hidden_act="gelu",
    )
    encoder = ViTModel(encoder_cfg, add_pooling_layer=False)

    def mlp(key: str):
        return MLP(
            input_dim=cfg[key]["input_dim"],
            output_dim=cfg[key]["output_dim"],
            hidden_dim=cfg[key]["hidden_dim"],
            norm_fn=torch.nn.BatchNorm1d,
        )

    model = JEPA(
        encoder=encoder,
        predictor=ARPredictor(**_constructor_kwargs(cfg["predictor"])),
        action_encoder=Embedder(**_constructor_kwargs(cfg["action_encoder"])),
        projector=mlp("projector"),
        pred_proj=mlp("pred_proj"),
    )
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = _remap_transformers_vit_keys_for_installed_version(sd)
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.requires_grad_(False)
    return model


def torch_info(info_np: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {key: torch.from_numpy(value.copy()) for key, value in info_np.items()}


def error_stats(actual: np.ndarray, expected: np.ndarray) -> dict[str, float | list[int]]:
    delta = np.abs(np.asarray(actual, dtype=np.float32) - np.asarray(expected, dtype=np.float32))
    return error_stats_from_delta(delta)


def error_stats_from_delta(delta: np.ndarray) -> dict[str, float | list[int]]:
    delta = np.asarray(delta, dtype=np.float32)
    return {
        "shape": list(delta.shape),
        "mean_abs": float(delta.mean()) if delta.size else 0.0,
        "std_abs": float(delta.std()) if delta.size else 0.0,
    }


def concat_error_stats(deltas: list[np.ndarray]) -> dict[str, float | list[int]]:
    flat = [np.asarray(delta, dtype=np.float32).reshape(-1) for delta in deltas]
    return error_stats_from_delta(np.concatenate(flat))


def jax_cost(model, info_np: dict[str, np.ndarray], candidates: np.ndarray) -> np.ndarray:
    info = {key: as_jax(value) for key, value in info_np.items()}
    return np.asarray(model.get_cost(info, as_jax(candidates)), dtype=np.float32)


def torch_cost(model, info_np: dict[str, np.ndarray], candidates: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return (
            model.get_cost(torch_info(info_np), torch.from_numpy(candidates.copy()))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )


def preprocess_image_to_nchw(image, image_size: int = 224) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.moveaxis(arr, 0, -1)
    if arr.shape[:2] != (image_size, image_size):
        image = Image.fromarray(arr)
        arr = np.asarray(
            image.resize((image_size, image_size), Image.Resampling.BILINEAR)
        )
    arr = arr.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.moveaxis(arr, -1, 0).astype(np.float32)


def preprocess_frames(frames: np.ndarray, *, image_size: int = 224) -> np.ndarray:
    return np.stack(
        [preprocess_image_to_nchw(frame, image_size=image_size) for frame in frames],
        axis=0,
    ).astype(np.float32)


def normalize_actions(actions: np.ndarray) -> np.ndarray:
    finite = actions[~np.isnan(actions).any(axis=1)].astype(np.float32)
    if finite.size == 0:
        raise ValueError("Cannot normalize actions: all rows contain NaNs.")
    mean = finite.mean(axis=0).astype(np.float32)
    std = finite.std(axis=0).astype(np.float32)
    std = np.where(std == 0, 1.0, std).astype(np.float32)
    return ((actions.astype(np.float32) - mean) / std).astype(np.float32)


def action_blocks(
    actions: np.ndarray,
    *,
    start_step: int,
    horizon: int,
    action_block: int,
) -> np.ndarray:
    blocks = []
    for idx in range(horizon):
        lo = start_step + idx * action_block
        hi = lo + action_block
        block = actions[lo:hi]
        if block.shape[0] != action_block:
            raise ValueError("Not enough actions to build requested action blocks.")
        blocks.append(block.reshape(-1))
    return np.stack(blocks).astype(np.float32)


def resolve_hdf5_path(path: str | Path, *, candidates: tuple[str, ...] = ()) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        for candidate in candidates:
            candidate_path = path / candidate
            if candidate_path.is_file():
                return candidate_path
        h5_files = sorted(path.glob("*.h5"))
        if len(h5_files) == 1:
            return h5_files[0]
    return path


def episode_index(f: h5py.File, *, total_rows: int) -> tuple[np.ndarray, np.ndarray]:
    if "ep_len" in f and "ep_offset" in f:
        return f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
    return np.asarray([total_rows], dtype=np.int64), np.asarray([0], dtype=np.int64)


def load_real_example(
    dataset: str | Path,
    *,
    raw_action_dim: int,
    sample_seed: int | None = None,
    image_size: int = 224,
    pixels_key: str = "pixels",
    action_key: str = "action",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    importlib.import_module("hdf5plugin")
    dataset = Path(dataset)
    relative_needed_steps = max(GOAL_OFFSET_STEPS + 1, HORIZON * ACTION_BLOCK)

    with h5py.File(dataset, "r") as f:
        if pixels_key not in f:
            raise KeyError(f"Dataset is missing required key {pixels_key!r}.")
        if action_key not in f:
            raise KeyError(f"Dataset is missing required key {action_key!r}.")

        raw_actions_all = f[action_key][:].astype(np.float32)
        if raw_actions_all.ndim != 2:
            raise ValueError(f"{action_key!r} must have shape (N, A).")
        if raw_actions_all.shape[1] != raw_action_dim:
            raise ValueError(
                f"{action_key!r} has action dim {raw_actions_all.shape[1]}, "
                f"expected {raw_action_dim}."
            )
        normalized_actions_all = normalize_actions(raw_actions_all)
        ep_len, ep_offset = episode_index(f, total_rows=raw_actions_all.shape[0])

        rng = np.random.default_rng(sample_seed) if sample_seed is not None else None
        candidates = list(range(len(ep_len)))
        if rng is not None:
            candidates = list(rng.permutation(candidates))

        selected_window = None
        for candidate in candidates:
            length = int(ep_len[candidate])
            max_start = length - relative_needed_steps
            if max_start < 0:
                continue
            offset = int(ep_offset[candidate])
            start_candidates = [0] if rng is None else list(rng.permutation(np.arange(max_start + 1)))
            for candidate_start in start_candidates:
                candidate_start = int(candidate_start)
                window_end = candidate_start + relative_needed_steps
                raw_window = raw_actions_all[offset + candidate_start : offset + window_end]
                if not np.isfinite(raw_window).all():
                    continue
                selected_window = (offset, length, candidate_start)
                break
            if selected_window is not None:
                break
        if selected_window is None:
            raise ValueError("No finite real-data episode window found for the requested example.")

        offset, length, selected_start = selected_window
        history_steps = tuple(selected_start + idx * ACTION_BLOCK for idx in range(HISTORY_SIZE))
        goal_step = selected_start + GOAL_OFFSET_STEPS
        history_indices = np.array([offset + step for step in history_steps])
        goal_index = offset + goal_step

        pixels = preprocess_frames(f[pixels_key][history_indices], image_size=image_size)
        goal = preprocess_frames(f[pixels_key][[goal_index]], image_size=image_size)
        episode_actions = normalized_actions_all[offset : offset + length]
        blocks = action_blocks(
            episode_actions,
            start_step=selected_start,
            horizon=HORIZON,
            action_block=ACTION_BLOCK,
        )

    info = {
        "pixels": np.broadcast_to(
            pixels[None, None],
            (1, 1) + pixels.shape,
        ).copy(),
        "goal": np.broadcast_to(
            goal[None, None],
            (1, 1) + goal.shape,
        ).copy(),
        "action": np.broadcast_to(
            blocks[None, None, :HISTORY_SIZE],
            (1, 1, HISTORY_SIZE, blocks.shape[-1]),
        ).copy(),
    }
    return info, blocks[None, None].copy()


def compare_on_info(
    torch_model,
    jax_model,
    info_np: dict[str, np.ndarray],
    candidates: np.ndarray,
) -> dict[str, Any]:
    costs_expected = torch_cost(torch_model, info_np, candidates)
    costs_actual = jax_cost(jax_model, info_np, candidates)
    return {
        "cost_error": error_stats(costs_actual, costs_expected),
    }


def compare_real_examples(
    torch_model,
    jax_model,
    examples: list[tuple[dict[str, np.ndarray], np.ndarray]],
) -> dict[str, Any]:
    cost_deltas = []
    for info, expert_sequence in examples:
        costs_expected = torch_cost(torch_model, info, expert_sequence)
        costs_actual = jax_cost(jax_model, info, expert_sequence)
        cost_deltas.append(np.abs(costs_actual - costs_expected))

    return {"cost_error": concat_error_stats(cost_deltas)}


def fake_inputs(action_dim: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(FAKE_SEED)
    info_np = {
        "pixels": rng.normal(size=(1, 1, 3, 3, 224, 224)).astype(np.float32),
        "goal": rng.normal(size=(1, 1, 1, 3, 224, 224)).astype(np.float32),
        "action": rng.normal(size=(1, 1, 3, action_dim)).astype(np.float32),
    }
    candidates = rng.normal(size=(1, 1, 5, action_dim)).astype(np.float32)
    return info_np, candidates


def compare_models(torch_model, jax_model) -> dict[str, Any]:
    action_dim = int(jax_model.action_encoder.patch_weight.shape[1])
    info_np, candidates = fake_inputs(action_dim)
    report = compare_on_info(torch_model, jax_model, info_np, candidates)
    report.update({"action_dim": action_dim})
    return report


def compare_fake_checkpoint(checkpoint: str) -> dict[str, Any]:
    report = compare_models(
        load_torch_lewm_from_hf(checkpoint),
        load_lewm_hf(checkpoint),
    )
    report.update({"checkpoint": checkpoint})
    return report


def compare_fake_jax_checkpoint(
    torch_checkpoint: str,
    jax_checkpoint: str,
    *,
    subfolder: str | None = None,
) -> dict[str, Any]:
    report = compare_models(
        load_torch_lewm_from_hf(torch_checkpoint),
        load_lewm_jax(jax_checkpoint, subfolder=subfolder),
    )
    report.update(
        {
            "torch_checkpoint": torch_checkpoint,
            "jax_checkpoint": jax_checkpoint,
        }
    )
    if subfolder is not None:
        report["jax_subfolder"] = subfolder
    return report


def compare_real_task(task: str, args) -> dict[str, Any]:
    spec = DEFAULT_TASKS[task]
    dataset_arg = getattr(args, f"{task}_dataset")
    dataset = resolve_hdf5_path(dataset_arg, candidates=spec["h5_candidates"])
    checkpoint = spec["checkpoint"]
    if args.checkpoint and len(args.task) == 1:
        checkpoint = args.checkpoint[0]

    if not dataset.is_file():
        message = f"Dataset not found: {dataset}"
        return {
            "status": "missing_dataset",
            "checkpoint": checkpoint,
            "dataset": str(dataset),
            "message": message,
        }

    torch_model = load_torch_lewm_from_hf(checkpoint)
    jax_source = args.jax_checkpoint[0] if args.jax_checkpoint and len(args.task) == 1 else None
    jax_subfolder = args.jax_subfolder[0] if args.jax_subfolder else None
    jax_model = (
        load_lewm_jax(jax_source, subfolder=jax_subfolder)
        if jax_source
        else load_lewm_hf(checkpoint)
    )
    action_dim = int(jax_model.action_encoder.patch_weight.shape[1])

    examples = []
    for example_idx in range(args.num_examples):
        info, expert_sequence = load_real_example(
            dataset,
            raw_action_dim=spec["raw_action_dim"],
            sample_seed=example_idx,
        )
        if expert_sequence.shape[-1] != action_dim:
            raise ValueError(
                f"{task} example action dim {expert_sequence.shape[-1]} "
                f"does not match checkpoint action dim {action_dim}."
            )
        examples.append((info, expert_sequence))

    report = compare_real_examples(
        torch_model,
        jax_model,
        examples,
    )
    report.update(
        {
            "status": "ok",
            "num_examples": len(examples),
            "checkpoint": checkpoint,
            "jax_checkpoint": jax_source or checkpoint,
            "dataset": str(dataset),
            "action_dim": action_dim,
            "raw_action_dim": spec["raw_action_dim"],
        }
    )
    if jax_subfolder is not None:
        report["jax_subfolder"] = jax_subfolder
    return report


def selected_checkpoints(args) -> list[str]:
    if args.checkpoint:
        return args.checkpoint
    return [DEFAULT_TASKS[task]["checkpoint"] for task in args.task]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare the JAX LeWM port against the PyTorch reference."
    )
    parser.add_argument("--mode", choices=("fake", "real"), default="fake")
    parser.add_argument(
        "--task",
        action="append",
        choices=tuple(DEFAULT_TASKS),
        default=None,
        help="Task(s) to check. Defaults to all four released tasks.",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        help=(
            "HF repo id or local checkpoint directory. In fake mode this may be repeated. "
            "In real mode it overrides the task checkpoint only when one task is selected."
        ),
    )
    parser.add_argument(
        "--jax-checkpoint",
        action="append",
        help=(
            "JAX-native Safetensors repo or local directory. In fake mode this may be repeated "
            "and is compared against --checkpoint/the default PyTorch source. In real mode it "
            "overrides the JAX model only when exactly one --task is set."
        ),
    )
    parser.add_argument(
        "--jax-subfolder",
        action="append",
        help="Checkpoint subfolder. When used, supply one for each --jax-checkpoint in order.",
    )
    parser.add_argument("--output-json", default=None)

    parser.add_argument("--pusht-dataset", default=DEFAULT_TASKS["pusht"]["dataset"])
    parser.add_argument("--cube-dataset", default=DEFAULT_TASKS["cube"]["dataset"])
    parser.add_argument("--tworoom-dataset", default=DEFAULT_TASKS["tworoom"]["dataset"])
    parser.add_argument("--reacher-dataset", default=DEFAULT_TASKS["reacher"]["dataset"])

    parser.add_argument("--num-examples", type=int, default=1)
    args = parser.parse_args()
    if args.jax_subfolder and len(args.jax_subfolder) != len(args.jax_checkpoint or []):
        parser.error("--jax-subfolder count must match --jax-checkpoint count.")

    args.task = args.task or list(DEFAULT_TASKS)
    report: dict[str, Any] = {
        "mode": args.mode,
        "tasks": args.task,
        "fake": {},
        "real": {},
    }
    if args.mode == "fake":
        torch_checkpoints = selected_checkpoints(args)
        if args.jax_checkpoint and len(args.jax_checkpoint) != len(torch_checkpoints):
            raise ValueError("--jax-checkpoint count must match fake-mode checkpoint count.")
        for idx, checkpoint in enumerate(torch_checkpoints):
            if args.jax_checkpoint:
                jax_checkpoint = args.jax_checkpoint[idx]
                subfolder = args.jax_subfolder[idx] if args.jax_subfolder else None
                suffix = f" ({subfolder})" if subfolder is not None else ""
                key = f"{checkpoint} -> {jax_checkpoint}{suffix}"
                report["fake"][key] = compare_fake_jax_checkpoint(
                    checkpoint,
                    jax_checkpoint,
                    subfolder=subfolder,
                )
            else:
                report["fake"][checkpoint] = compare_fake_checkpoint(checkpoint)

    if args.mode == "real":
        if args.checkpoint and len(args.task) != 1:
            raise ValueError("--checkpoint can override real mode only when exactly one --task is set.")
        if args.jax_checkpoint and len(args.task) != 1:
            raise ValueError("--jax-checkpoint can override real mode only when exactly one --task is set.")
        for task in args.task:
            report["real"][task] = compare_real_task(task, args)

    text = json.dumps(report, indent=2)
    print(text)
    if args.output_json is not None:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n")


if __name__ == "__main__":
    main()
