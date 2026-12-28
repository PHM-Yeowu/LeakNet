import math
import time

from absl import logging

import jax
import jax.numpy as jnp
from jax import random

import torch

from leaknet import network, samples
from leaknet.evaluation import LARGE_LEAK, PRECISION
from leaknet.network import to_torch
from leaknet.samples import PIPELINES, RANGES, TOL


def create_sample_fns(config):
    """Get jitted functions that simulate samples and measure their signals."""
    pipeline, rg = PIPELINES[config.pipeline], RANGES[config.ranges]
    B = config.training.pool_size

    @jax.jit
    def simulate(key):
        return samples.simulate_samples(key, B, pipeline, B // 2, rg)

    @jax.jit
    def measure(key, g):
        x, _ = samples.measure(key, g["h"], g["states"], pipeline, rg)
        return network.create_inputs(
            x, g["V0"], g["V0_base"], g["H0"], g["has_base"]
        )

    return simulate, measure


def sample_batches(config):
    """Endless batches of new samples, half of each with a baseline signal.

    A pool of tests is simulated on the GPU, measured num_views times with new
    errors of the sensor and then discarded.
    """
    simulate, measure = create_sample_fns(config)
    training = config.training
    half = training.pool_size // 2
    rng_key = random.PRNGKey(39000 + config.seed)
    i = 0
    while True:
        key = random.fold_in(rng_key, i)
        g = simulate(key)
        y = g["targets"]
        maps = [y["leaks"], y["near"][:, None], y["features"]]
        maps = to_torch(jnp.concatenate(maps, 1).astype(jnp.float32))
        count = to_torch(g["states"]["K"].astype(jnp.int32)).long()
        valid = to_torch(g["valid"].astype(jnp.float32))
        for view in range(training.num_views):
            f, z = measure(random.fold_in(key, view + 1), g)
            f, z = to_torch(f), to_torch(z)
            idx = torch.randperm(half, device="cuda")
            idx_base = half + torch.randperm(half, device="cuda")
            idx = torch.stack([idx, idx_base], 1).flatten()
            for j in idx.split(training.batch_size):
                yield f[j], z[j], maps[j], count[j], valid[j]
        i += 1


class Evaluator:
    """Recall of the large leaks on new samples of another random stream."""

    def __init__(self, config, num_pools=8):
        simulate, measure = create_sample_fns(config)
        data = []
        for i in range(num_pools):
            g = simulate(random.fold_in(random.PRNGKey(987654321), i))
            f, z = measure(random.PRNGKey(123456789 + i), g)
            d = [g["states"]["s"], g["states"]["lam"]]
            d += [g["valid"], g["has_base"]]
            d = [to_torch(v.astype(jnp.float32)) for v in d]
            data.append([to_torch(f).cpu(), to_torch(z)] + d)
        self.data = [torch.cat(v) for v in zip(*data)]

    @torch.no_grad()
    def __call__(self, model):
        f, z, s, lam, valid, has_base = self.data
        with torch.autocast("cuda", torch.bfloat16):
            maps = [
                model(f[i : i + 256].cuda(), z[i : i + 256])[0]
                for i in range(0, len(f), 256)
            ]
        probs = torch.cat(maps).sigmoid()
        log_dict = {}
        for mode, part in (("nobase", has_base == 0), ("base", has_base > 0)):
            part = part & (valid > 0)
            locations, scores = network.locate(probs[part])
            gap = (locations[..., None] - s[part].nan_to_num(9.0)[:, None]).abs()
            hit = gap <= TOL  # (B, 3 locations, 3 leaks)
            large = lam[part] >= LARGE_LEAK

            # Lowest score at which the precision reaches its target
            v, order = scores.flatten().sort(descending=True)
            right = hit.any(2).flatten()[order].float().cumsum(0)
            right = right / torch.arange(1, len(v) + 1, device="cuda")
            last = torch.nonzero(right >= PRECISION)
            threshold = v[last[-1, 0]] if len(last) else torch.inf
            detected = hit & (scores >= threshold)[..., None]
            log_dict[mode + "/top3_recall"] = hit.any(1)[large].float().mean()
            log_dict[mode + "/recall"] = detected.any(1)[large].float().mean()
        return log_dict


def create_optimizers(config, model):
    """Muon for the matrices of the encoder and AdamW for all other weights."""
    body = [p for p in model.blocks.parameters() if p.ndim == 2]
    body_ids = {id(p) for p in body}
    rest = [p for p in model.parameters() if id(p) not in body_ids]
    optim, training = config.optim, config.training
    optimizers = [
        torch.optim.Muon(
            body,
            lr=optim.learning_rate,
            weight_decay=optim.weight_decay,
            momentum=0.95,
            adjust_lr_fn="match_rms_adamw",
        ),
        torch.optim.AdamW(
            rest,
            lr=optim.learning_rate_rest,
            betas=(0.9, 0.99),
            weight_decay=0.0,
            fused=True,
        ),
    ]
    num_steps = training.num_samples / training.batch_size

    def schedule(step):
        warmup = min(1.0, (step + 1) / optim.warmup_steps)
        progress = min(1.0, (step + 1) / num_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return warmup * (0.001 + 0.999 * cosine)

    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(tx, schedule) for tx in optimizers
    ]
    return optimizers, schedulers


def train(config, path):
    """Train the network of one pipeline and save its weights to path."""
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("high")
    model = network.LeakNet(config.arch.hidden_dim, config.arch.num_layers)
    model = model.cuda()
    optimizers, schedulers = create_optimizers(config, model)
    evaluator = Evaluator(config)
    model_fn = torch.compile(model)
    batches = sample_batches(config)
    params = list(model.parameters())

    num_steps = math.ceil(config.training.num_samples / config.training.batch_size)
    start, losses = time.time(), []
    for step in range(1, num_steps + 1):
        f, z, maps_ref, count_ref, valid = next(batches)
        with torch.autocast("cuda", torch.bfloat16):
            maps, count = model_fn(f, z)
        loss, map_losses = network.compute_loss(
            maps, count, maps_ref, count_ref, valid
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, config.optim.max_grad_norm)
        for tx, scheduler in zip(optimizers, schedulers):
            tx.step()
            tx.zero_grad(set_to_none=True)
            scheduler.step()
        losses.append(torch.stack([loss.detach(), map_losses[network.LARGE]]))

        if step % config.logging.log_every_steps == 0 or step == num_steps:
            loss, large = torch.stack(losses).mean(0).tolist()
            losses = []
            assert math.isfinite(loss), f"The loss is not finite at step {step}."
            logging.info(
                "step {}: loss {:.4g}, large leaks {:.4g}, {:.2f} hours".format(
                    step, loss, large, (time.time() - start) / 3600
                )
            )
        if step % config.logging.eval_every_steps == 0 or step == num_steps:
            log_dict = evaluator(model)
            logging.info(
                "step {}: ".format(step)
                + ", ".join("{} {:.3f}".format(k, v) for k, v in log_dict.items())
            )
    torch.save(model.state_dict(), path)
