"""Network that reads the pressure signal of one pipeline and marks its leaks.

The tokens are windows of the signal, two condition tokens and one token for
each of 32 segments of the pipeline. A segment token returns the logits of the
bins of its segment in eight maps: leaks of four classes of the flow ratio (the
last one holds the large leaks), a leak of any size within TOL of the bin,
increases of the impedance, decreases of the impedance and side branches.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from leaknet.samples import G, NUM_BINS, T_NET, joukowsky_head

PATCH, STRIDE = 16, 8  # values of a window, values between two windows
FINE = 400  # values at full rate, later ones are averaged in pairs
NUM_WINDOWS = (FINE + (T_NET - FINE) // 2) // STRIDE
NUM_PRE = 13  # values before the closure
NUM_SEGMENTS = 32
NUM_INPUTS, NUM_SCALARS = 3 * (2 * PATCH + 2), 6
NUM_MAPS, LARGE, NEAR = 8, 3, 4  # maps, those of the large and of all leaks
MAP_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 0.1, 0.2, 0.2, 0.2)
# mean number of marked bins of every map, for the initial bias
MAP_COUNTS = [1.67 * p for p in (0.354, 0.185, 0.169, 0.292)]
MAP_COUNTS += [1.67 * 0.04 * NUM_BINS, 0.3, 0.3, 0.4]


def to_torch(x):
    """Copy a JAX array, whose memory JAX may use again while torch reads it."""
    x = torch.from_dlpack(jax.block_until_ready(x)).clone()
    torch.cuda.synchronize()
    return x


def create_inputs(x, V0, V0_base, H0, has_base):
    """Get the inputs of the window and condition tokens for x (B, T, 2).

    The three channels are the test signal, the baseline signal and their
    difference. Every window is described by its shape and its mean level in a
    linear scale and in a logarithmic scale above the noise of the signal, so
    small reflections are not negligible compared with the incident wave.
    """
    has_base = has_base.astype(jnp.float32)[:, None]
    x = x - x[:, :NUM_PRE].mean(1, keepdims=True)
    noise = jnp.maximum(x[:, :NUM_PRE].std(1), 5e-4)
    noise_base = jnp.where(has_base[:, 0] > 0, noise[:, 1], noise[:, 0])
    noise = jnp.stack([noise[:, 0], noise_base], 1)
    both = jnp.sqrt((noise**2).sum(1, keepdims=True))
    scale = jnp.concatenate([noise, both], 1)[..., None, None]

    test, base = x[..., 0], x[..., 1]
    x = jnp.stack([test, base * has_base, (test - base) * has_base], 1)
    late = x[..., FINE:].reshape(len(x), 3, -1, 2).mean(-1)
    x = jnp.concatenate([x[..., :FINE], late], -1)
    x = jnp.pad(x, ((0, 0), (0, 0), (0, PATCH - STRIDE)), mode="edge")
    idx = jnp.arange(NUM_WINDOWS)[:, None] * STRIDE + jnp.arange(PATCH)
    x = x[:, :, idx]  # (B, 3, NUM_WINDOWS, PATCH)
    level = x.mean(-1, keepdims=True)
    x = x - level
    x_noise = jnp.arcsinh(x / (2 * scale))
    level_noise = jnp.arcsinh(level / (2 * scale))
    f = jnp.concatenate([10 * x, x_noise, level, level_noise], -1)
    f = f.transpose(0, 2, 1, 3).reshape(len(x), NUM_WINDOWS, NUM_INPUTS)

    z = [jnp.log(V0) + 1.4, jnp.log(H0 * G / (400 * V0)) - 1]
    z += [has_base[:, 0], (V0_base / V0 - 1) * 5]
    z += [jnp.log10(noise[:, 0]) + 2, jnp.log10(noise[:, 1]) + 2]
    return f, jnp.stack(z, 1)


def Norm(dim):
    return nn.LayerNorm(dim, bias=False)


class Block(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.norm1, self.norm2 = Norm(hidden_dim), Norm(hidden_dim)
        self.norm_q = Norm(hidden_dim // num_heads)
        self.norm_k = Norm(hidden_dim // num_heads)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.up = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.down = nn.Linear(4 * hidden_dim, hidden_dim)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q, k = self.norm_q(q).type_as(v), self.norm_k(k).type_as(v)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        y = F.gelu(self.up(self.norm2(x)), approximate="tanh")
        return x + self.down(y)


class LeakNet(nn.Module):
    def __init__(self, hidden_dim=384, num_layers=8):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(NUM_INPUTS, 2 * hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.embed_scalars = nn.Sequential(
            nn.Linear(NUM_SCALARS, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, 2 * hidden_dim),
        )
        self.time_embs = nn.Parameter(
            0.02 * torch.randn(NUM_WINDOWS, hidden_dim)
        )
        self.segment_embs = nn.Parameter(
            0.02 * torch.randn(NUM_SEGMENTS, hidden_dim)
        )
        num_heads = hidden_dim // 32
        self.blocks = nn.ModuleList(
            [Block(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.norm = Norm(hidden_dim)
        self.head = nn.Linear(hidden_dim, NUM_BINS // NUM_SEGMENTS * NUM_MAPS)
        self.head_count = nn.Linear(hidden_dim, 4)

        sd = 0.02 / np.sqrt(2 * num_layers)
        for block in self.blocks:
            layers = (block.qkv, block.up, block.proj, block.down)
            for layer, std in zip(layers, (0.02, 0.02, sd, sd)):
                nn.init.trunc_normal_(layer.weight, 0.0, std)
                nn.init.zeros_(layer.bias)
        for layer in (self.head, self.head_count):
            nn.init.normal_(layer.weight, 0.0, 0.002)
            nn.init.zeros_(layer.bias)
        # start from the proportion of marked bins
        p = torch.tensor(MAP_COUNTS) / NUM_BINS
        with torch.no_grad():
            bias = (p / (1 - p)).log().repeat(NUM_BINS // NUM_SEGMENTS)
            self.head.bias.copy_(bias)

    def forward(self, f, z):
        """Logits of the maps (B, NUM_MAPS, NUM_BINS) and of the count (B, 4)."""
        B = len(f)
        scalars = self.embed_scalars(z).view(B, 2, -1)
        windows = self.embed(f) + self.time_embs
        segments = self.segment_embs.expand(B, -1, -1)
        x = torch.cat([scalars, windows, segments], 1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        maps = self.head(x[:, -NUM_SEGMENTS:]).float()
        maps = maps.view(B, NUM_BINS, NUM_MAPS).transpose(1, 2)
        return maps, self.head_count(x[:, 0]).float()


def compute_loss(maps, count, maps_ref, count_ref, valid):
    """Binary cross-entropy of the maps and cross-entropy of the number of leaks.

    Also returns the term of every map. Samples that are not `valid` do not
    count.
    """
    loss = F.binary_cross_entropy_with_logits(maps, maps_ref, reduction="none")
    loss = loss.sum(-1)
    map_losses = (loss * valid[:, None]).sum(0) / valid.sum()
    count_loss = F.cross_entropy(count, count_ref, reduction="none")
    count_loss = (count_loss * valid).sum() / valid.sum()
    weights = map_losses.new_tensor(MAP_WEIGHTS)
    return (map_losses * weights).sum() + 0.1 * count_loss, map_losses.detach()


def locate(probs):
    """Three candidate locations (B, 3) with their scores, best first.

    Five bins lie within TOL of a location. The three locations with the
    largest probability of a leak in these bins from the two classes with the
    largest flow ratios are taken one after another. The score is the
    probability that a leak of any size lies within TOL of the location.
    """
    ranks = probs[:, LARGE - 1 : LARGE + 1].sum(1)
    leaks = probs[:, : LARGE + 1].sum(1)  # all classes
    bins = torch.arange(NUM_BINS, device=probs.device)
    idx, scores = [], []
    for _ in range(3):
        mean = F.avg_pool1d(ranks[:, None], 5, 1, 2)[:, 0]
        i = mean.argmax(1, keepdim=True)
        inside = (bins - i).abs() <= 2
        in_window = (leaks * inside).sum(1, keepdim=True)
        idx.append(i)
        scores.append(torch.minimum(probs[:, NEAR].gather(1, i), in_window))
        ranks, leaks = ranks * ~inside, leaks * ~inside
    scores, order = torch.cat(scores, 1).sort(1, descending=True)
    idx = torch.cat(idx, 1).gather(1, order)
    return (idx + 0.5) / NUM_BINS, scores


def get_path(workdir, config):
    name = "{}_{}_s{}.pt".format(config.name, config.pipeline, config.seed)
    return os.path.join(workdir, "networks", name)


def load_network(path):
    weights = torch.load(path, map_location="cuda", weights_only=True)
    num_layers = sum(key.endswith("qkv.weight") for key in weights)
    model = LeakNet(weights["time_embs"].shape[1], num_layers).cuda()
    model.load_state_dict(weights)
    return model.eval()


@torch.no_grad()
def predict(model, signals, pipeline, with_base):
    """Probabilities (P, NUM_MAPS, NUM_BINS) for signals in meters of head."""
    V0, V0_base = signals["V0"], signals["V0_base"]
    x = signals["h"] / joukowsky_head(V0, pipeline)[:, None]
    x_base = 0 * x
    if with_base:
        x_base = signals["h_base"] / joukowsky_head(V0_base, pipeline)[:, None]
    else:
        V0_base = V0
    x = np.stack([x, x_base], -1)[:, :T_NET]
    has_base = np.full(len(V0), float(with_base))
    inputs = (x, V0, V0_base, signals["H0"], has_base)
    f, z = create_inputs(*[jnp.asarray(v, jnp.float32) for v in inputs])
    batches = zip(to_torch(f).split(128), to_torch(z).split(128))
    return torch.cat([model(f, z)[0] for f, z in batches]).sigmoid()
