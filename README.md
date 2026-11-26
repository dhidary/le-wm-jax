# LeWorldModel (JAX)

JAX/Equinox port of [LeWorldModel / LeWM](https://github.com/lucas-maes/le-wm), with released
PushT, Cube, TwoRooms, and Reacher checkpoints available as JAX-native Safetensors. Parity tested on CPU and v4, v5e, and v6e TPUs.

## Install

CPU:

```bash
uv sync
```

Google Cloud TPU VM:

```bash
uv sync
uv pip install -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
uv run python -c "import jax; print(jax.devices())" #run with --worker=all if multi-host
```

## Load A Ported JAX Checkpoint

```python
from le_wm_jax.checkpoint import load_lewm_jax

model = load_lewm_jax("DavidHidary/lewm-jax", subfolder="pusht")
```

All four checkpoints are in [DavidHidary/lewm-jax](https://huggingface.co/DavidHidary/lewm-jax). Pass the environment's folder name as `subfolder`. Each folder contains `config.json` and `model.safetensors`.

| Environment | `subfolder` |
| --- | --- |
| PushT | [`pusht`](https://huggingface.co/DavidHidary/lewm-jax/tree/main/pusht) |
| Cube | [`cube`](https://huggingface.co/DavidHidary/lewm-jax/tree/main/cube) |
| TwoRooms | [`tworooms`](https://huggingface.co/DavidHidary/lewm-jax/tree/main/tworooms) |
| Reacher | [`reacher`](https://huggingface.co/DavidHidary/lewm-jax/tree/main/reacher) |

## Load An Original LeWM Checkpoint

The original LeWM releases are PyTorch `weights.pt` checkpoints on Hugging Face. This loader reads
the original checkpoint and maps it into the JAX/Equinox model in memory:

```python
from le_wm_jax.checkpoint import load_lewm_hf

model = load_lewm_hf("quentinll/lewm-pusht")
```

Original checkpoints:

```text
pusht     quentinll/lewm-pusht
cube      quentinll/lewm-cube
tworoom   quentinll/lewm-tworooms
reacher   quentinll/lewm-reacher
```

## Run Inference

Minimal cost example:

```python
import jax.numpy as jnp

from le_wm_jax.checkpoint import load_lewm_jax

model = load_lewm_jax("DavidHidary/lewm-jax", subfolder="pusht")

info = {
    "pixels": jnp.zeros((1, 1, 3, 3, 224, 224), dtype=jnp.float32),
    "goal": jnp.zeros((1, 1, 1, 3, 224, 224), dtype=jnp.float32),
    "action": jnp.zeros((1, 1, 3, 10), dtype=jnp.float32),
}
action_candidates = jnp.zeros((1, 1, 5, 10), dtype=jnp.float32)

cost = model.get_cost(info, action_candidates)
```

For TPU, use the same model and arrays after installing `jax[tpu]`. Set `JAX_DEFAULT_MATMUL_PRECISION=highest` for closer fp32 behavior on TPU, and run multi-host TPU commands on all workers together. You can wrap calls with `equinox.filter_jit`:

```python
import equinox as eqx

cost_fn = eqx.filter_jit(lambda model, info, actions: model.get_cost(info, actions))
cost = cost_fn(model, info, action_candidates)
```

## Plan With CEM

```python
from le_wm_jax.planner import PlannerConfig, cem_plan

config = PlannerConfig(horizon=5, num_samples=300, topk=30, n_steps=30, seed=42)
result = cem_plan(model, info, config, action_dim=10)

print(result.best_cost)
print(result.best_sequence.shape)
```

## PyTorch Parity

The JAX port has been checked against the original PyTorch checkpoints on the real HDF5 datasets.

```text
task      cost error
pusht     2.21e-5 +- 6.03e-5
cube      1.03e-5 +- 1.29e-5
tworoom   1.21e-4 +- 1.49e-4
reacher   7.38e-6 +- 6.22e-6
```

Run parity for one real dataset:

```bash
uv run python torch_reference/compare.py \
  --mode real \
  --task pusht \
  --checkpoint quentinll/lewm-pusht \
  --jax-checkpoint DavidHidary/lewm-jax \
  --jax-subfolder pusht \
  --pusht-dataset /path/to/pusht_expert_train.h5 \
  --num-examples 100 \
  --output-json /tmp/lewm_pusht_compare.json
```

Useful parity flags:

```text
--task pusht      --pusht-dataset /path/to/pusht_expert_train.h5
--task cube       --cube-dataset /path/to/cube.h5
--task tworoom    --tworoom-dataset /path/to/tworoom.h5
--task reacher    --reacher-dataset /path/to/reacher.h5

--mode fake       no-dataset smoke check
--num-examples N  number of real examples to compare
```

Omit `--jax-checkpoint` to map the original PyTorch checkpoint into JAX in memory. The comparison
script reports compact cost errors as JSON. On TPU, run parity with `JAX_DEFAULT_MATMUL_PRECISION=highest`.


## License

MIT. This is a JAX/Equinox port of [LeWorldModel](https://github.com/lucas-maes/le-wm), originally
released under MIT by Lucas Maes. The copied PyTorch reference files in `torch_reference/` retain
their original MIT license notice.

## Support
This work was supported by Google’s TPU Research Cloud (TRC) program: https://sites.research.google/trc/.
