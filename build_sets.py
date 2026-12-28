import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from absl import app
from absl import flags
from absl import logging
from ml_collections import config_flags

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import jit, random

from leaknet import samples
from leaknet.samples import OUT_OF_DISTRIBUTION, PIPELINES, RANGES, T_ALL

FLAGS = flags.FLAGS

flags.DEFINE_string("workdir", "results", "Directory to store the sets.")

config_flags.DEFINE_config_file(
    "config",
    "configs/leaknet.py",
    "File path to the configuration.",
    lock_config=True,
)

FINE = 400  # reaches of the pipeline, four times those of the training
BATCH_SIZE = 64
SEEDS = {"validation": 480, "in_distribution": 481, "out_of_distribution": 482}


def simulate(key, pipeline, rg):
    """A batch of signals from a fine grid, with the true leaks."""
    B, dtype = BATCH_SIZE, jnp.float64
    g = samples.simulate_samples(key, B, pipeline, B, rg, FINE, T_ALL, dtype)
    d, subkey = g["states"], random.fold_in(key, 1)
    x, _ = samples.measure(subkey, g["h"], d, pipeline, rg, FINE, T_ALL)
    data = {k: g[k] for k in ("V0", "V0_base", "H0")}
    data["h"], data["h_base"] = x[..., 0], x[..., 1]
    return data | {"s": d["s"], "lam": d["lam"]}, g["valid"]


def build(name, config):
    """Signals in meters of head and leaks of the valid samples of a set."""
    pipeline = PIPELINES[config.pipeline]
    rng_key = random.PRNGKey(SEEDS[name])
    rng_key = random.fold_in(rng_key, list(PIPELINES).index(config.pipeline))
    kinds, num_samples = {"in distribution": RANGES[config.test_ranges]}, 500
    if name == "out_of_distribution":
        kinds, num_samples = OUT_OF_DISTRIBUTION, 50  # of every type
    parts = []
    for i, (kind, rg) in enumerate(kinds.items()):
        simulate_fn = jit(lambda key: simulate(key, pipeline, rg))
        key, batch, num = random.fold_in(rng_key, i), 0, 0
        while num < num_samples:
            data, valid = jax.device_get(simulate_fn(random.fold_in(key, batch)))
            idx = np.flatnonzero(valid)[: num_samples - num]
            data = {k: v[idx] for k, v in data.items()}
            for h, V0 in (("h", "V0"), ("h_base", "V0_base")):
                x_scale = samples.joukowsky_head(data[V0], pipeline)
                data[h] = data[h] * x_scale[:, None]
            data["kind"] = np.full(len(idx), kind)
            parts.append(data)
            batch, num = batch + 1, num + len(idx)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main(argv):
    config = FLAGS.config
    path = os.path.join(FLAGS.workdir, "sets")
    os.makedirs(path, exist_ok=True)
    for name in SEEDS:
        data = build(name, config)
        np.savez(os.path.join(path, f"{config.pipeline}_{name}.npz"), **data)
        logging.info("{} {}: {} samples".format(name, config.pipeline, len(data["s"])))


if __name__ == "__main__":
    app.run(main)
