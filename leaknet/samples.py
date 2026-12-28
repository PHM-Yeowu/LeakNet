"""Simulated tests of one pipeline whose state is not fully known.

The drawing is fixed. The leaks, the unknown pipe features (impedance changes
and dead-end side branches), the wave speed, the friction, the viscoelasticity
of the wall, the valve closure and the errors of the sensor are drawn at random
for every sample. `simulate_samples` draws the states and simulates their
heads, `measure` turns the heads into the signals of a sensor, and `targets`
marks the leaks and the features in the maps that the network learns.

Times are normalized by the travel time tau = L / a of the drawing and signals
by its Joukowsky head, with 100 values per tau from T0. Leak locations are
fractions of the length from the reservoir. Features sit at fractions of the
travel time, in which the grid of the solver is even. The baseline signal of
the intact pipeline is called `base`.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import random, vmap

from leaknet.transient import simulate

G, ATM = 9.81, 10.33  # m/s2, atmospheric head (m)
STEPS, T0 = 100, -0.2  # values per tau, time of the first value
T_NET, T_ALL = 960, 1200  # values read by the network, values stored
N = 100  # reaches of the pipeline in the training samples
N_TRY = 32  # candidates of a rejection sample
NUM_LEAKS = (0.1, 0.35, 0.33, 0.22)  # proportions of 0, 1, 2, 3 leaks
LAM_MIN, LAM_MAX = 0.003, 2.0  # leak flow ratio
A_MIN, A_MAX = 0.80, 1.25  # wave speed of the drawing over the true one

NUM_BINS = 128  # bins of the maps
TOL = 0.02  # tolerance of a location over the length
FLOW_CLASSES = np.log([0.03, 0.1, 0.3])  # bounds of the four classes


class Pipeline(NamedTuple):
    """What the drawing tells."""

    L: float  # length from the reservoir to the valve (m)
    D: float  # internal diameter (m)
    a: float  # theoretical wave speed (m/s)
    H0: float  # reservoir head (m)

    @property
    def tau(self):
        return self.L / self.a


PIPELINES = {
    "chamran": Pipeline(158.0, 0.0505, 406.0, 41.7),
    "perugia": Pipeline(166.28, 0.0933, 377.15, 19.27),
    "perugia_branched": Pipeline(259.6, 0.0933, 383.03, 22.70),
}


class Ranges(NamedTuple):
    """Ranges of what the drawing does not tell."""

    creep: tuple = (0.02, 2.0)  # creep compliance over the elastic one
    p_elastic: float = 0.35  # proportion of pipelines without creep
    creep_day: float = 0.15  # sd of the log creep between two tests
    p_valve: float = 0.3  # proportion with the sensor at the valve
    sensor: tuple = (0.0, 0.03)  # otherwise its distance over the length
    shift: float = 0.05  # largest time offset
    wave: tuple = (0.0, 0.04)  # sd of the wave speed along the pipeline
    num_features: tuple = (0.4, 0.4, 0.2)  # proportions of 0, 1, 2 features
    reflection: tuple = (0.01, 0.2)  # reflection coefficient
    branch_d: tuple = (0.15, 0.7)  # diameter of a side branch over the pipeline's
    branch_l: tuple = (0.015, 0.105)  # length of a side branch over the pipeline's
    p_end: float = 0.25  # proportion of the changed sections at an end
    ku: tuple = (0.0, 0.05)  # unsteady friction coefficient
    alpha: tuple = (0.5, 0.5)  # exponent of the orifice equation
    air: tuple = (0.0, 0.0)  # volume of an air pocket over the pipeline's
    blockage: tuple = (0.0, 0.0)  # head loss of a partial blockage over a V0 / g


RANGES = {
    "default": Ranges(),
    "no_features": Ranges(num_features=(1.0, 0.0, 0.0)),
    "long_branches": Ranges(branch_d=(0.15, 1.0), branch_l=(0.015, 0.5)),
}

# One quantity outside of its training range at a time, or another type of feature
OUT_OF_DISTRIBUTION = {
    "creep compliance": Ranges(creep=(2.0, 4.0), p_elastic=0.0),
    "distant sensor": Ranges(p_valve=0.0, sensor=(0.03, 0.06)),
    "variation of wave speed": Ranges(wave=(0.04, 0.08)),
    "three pipe features": Ranges(num_features=(0.0, 0.0, 0.0, 1.0)),
    "orifice exponent": Ranges(alpha=(0.7, 1.5)),
    "air pocket": Ranges(air=(2e-5, 3e-4)),
    "partial blockage": Ranges(blockage=(0.02, 0.3)),
}


def uniform(key, shape, lo, hi):
    return random.uniform(key, shape, jnp.float32, lo, hi)


def log_uniform(key, shape, lo, hi):
    return jnp.exp(uniform(key, shape, np.log(lo), np.log(hi)))


def random_sign(key, shape):
    return jnp.where(random.bernoulli(key, 0.5, shape), 1.0, -1.0)


def first(ok, *xs):
    """First allowed candidate of the last axis, and whether there is one."""
    i = jnp.argmax(ok, -1)[..., None]
    return [jnp.take_along_axis(x, i, -1)[..., 0] for x in xs] + [ok.any(-1)]


def draw_features(key, B, rg):
    """Unknown pipe features: impedance changes and dead-end side branches.

    `kind` is 0 for a section of another diameter, 1 for a side branch and -1
    for none. Features stay 0.03 away from each other and from the ends of the
    pipeline, except for sections that begin at the reservoir or end at the
    valve.
    """
    J = max(len(rg.num_features) - 1, 1)
    keys = random.split(key, 9)
    n = random.choice(
        keys[0], len(rg.num_features), (B,), p=jnp.array(rg.num_features)
    )
    kind = random.bernoulli(keys[1], 0.5, (B, J)).astype(int)
    kind = jnp.where(jnp.arange(J) < n[:, None], kind, -1)

    shape = (B, J, N_TRY)
    width = uniform(keys[2], shape, 0.015, 0.305)
    section = kind[..., None] == 0
    a_section = 0.03 + uniform(keys[3], shape, 0.0, 1.0) * (0.94 - width)
    at_end = random.uniform(random.fold_in(key, 9), (B, J, 1))
    a_section = jnp.where(at_end < rg.p_end, 1 - width, a_section)
    a_section = jnp.where(at_end < rg.p_end / 2, 0.0, a_section)
    a = jnp.where(section, a_section, uniform(keys[4], shape, 0.03, 0.97))
    b = jnp.where(section, a + width, a)
    x0, x1 = [], []
    for i in range(J):
        ok = jnp.ones((B, N_TRY), bool)
        for l in range(i):
            left = b[:, i] + 0.03 <= x0[l][:, None]
            right = a[:, i] >= x1[l][:, None] + 0.03
            ok = ok & ((kind[:, l, None] < 0) | left | right)
        x0_i, x1_i, found = first(ok, a[:, i], b[:, i])
        x0.append(x0_i)
        x1.append(x1_i)
        kind = kind.at[:, i].set(jnp.where(found, kind[:, i], -1))

    r = random_sign(keys[5], (B, J))
    r = r * log_uniform(keys[6], (B, J), *rg.reflection)
    d_section = jnp.sqrt((1 - r) / (1 + r))
    d_branch = uniform(keys[7], (B, J), *rg.branch_d)
    d = jnp.where(kind == 0, d_section, jnp.where(kind == 1, d_branch, 1.0))
    return {
        "kind": kind,
        "x0": jnp.stack(x0, 1),
        "x1": jnp.stack(x1, 1),
        "d": d,
        "l": uniform(keys[8], (B, J), *rg.branch_l),
    }


def travel_fraction(s, e):
    """Fraction of the travel time at the fraction s of the length.

    `e` (B, N) is the deviation of the wave speed of every reach.
    """
    x = jnp.pad(jnp.cumsum(1 + e, 1), ((0, 0), (1, 0))) / e.shape[1]
    grid = jnp.linspace(0, 1, x.shape[1])
    return vmap(lambda s, x: jnp.interp(s, x, grid))(s, x)


def draw_leaks(key, B, features, e):
    """Number K, locations s, flow ratios lam (B, 3) and travel fractions u.

    Leaks stay 0.03 away from each other and from the features. The slots of
    absent leaks hold s = nan and lam = 0.
    """
    keys = random.split(key, 3)
    K = random.choice(keys[0], 4, (B,), p=jnp.array(NUM_LEAKS))
    s_try = uniform(keys[1], (B, 3, N_TRY), 0.03, 0.97)
    u_try = travel_fraction(s_try.reshape(B, -1), e).reshape(B, 3, N_TRY)
    ends = jnp.concatenate([features["x0"], features["x1"]], 1)
    absent = jnp.concatenate([features["kind"], features["kind"]], 1) < 0
    far = jnp.abs(u_try[..., None] - ends[:, None, None]) >= 0.03
    free = (far | absent[:, None, None]).all(-1)
    s, u = [], []
    for i in range(3):
        ok = free[:, i]
        for u_l in u:
            ok = ok & (jnp.abs(u_try[:, i] - u_l[:, None]) > 0.03)
        s_i, u_i, _ = first(ok, s_try[:, i], u_try[:, i])
        s.append(s_i)
        u.append(u_i)
    there = jnp.arange(3) < K[:, None]
    s = jnp.where(there, jnp.stack(s, 1), jnp.nan)
    lam = log_uniform(keys[2], (B, 3), LAM_MIN, LAM_MAX)
    return K, s, jnp.where(there, lam, 0.0), jnp.stack(u, 1)


def draw_other_feature(key, B, d, rg):
    """Location u and size of an air pocket or of a partial blockage.

    It stays 0.03 away from the leaks, the features and the ends.
    """
    keys, features = random.split(key, 2), d["features"]
    u = uniform(keys[0], (B, N_TRY), 0.03, 0.97)
    there = [features["kind"], features["kind"], d["K"][:, None] - 1 - jnp.arange(3)]
    there = jnp.concatenate(there, 1) >= 0
    others = jnp.concatenate([features["x0"], features["x1"], d["u"]], 1)
    far = jnp.abs(u[..., None] - others[:, None]) >= 0.03
    u, found = first((far | ~there[:, None]).all(-1), u)
    lo, hi = rg.air if rg.air[1] > 0 else rg.blockage
    size = log_uniform(keys[1], (B,), lo, hi)
    return {"u": u, "size": jnp.where(found, size, 0.0)}


def draw_slow_phase(key, B):
    """Slow start of half of the closures: duration and drop of the opening."""
    keys = random.split(key, 3)
    slow = random.bernoulli(keys[0], 0.5, (B,))
    toe_t = uniform(keys[1], (B,), 0.01, 0.05)
    toe_d = uniform(keys[2], (B,), 0.0, 0.08)
    return jnp.where(slow, toe_t, 0.0), jnp.where(slow, toe_d, 0.0)


def draw_states(key, B, pipeline, rg, n=N):
    """State of B pipelines, and what differs for their baseline signals."""
    keys = iter(random.split(key, 40))

    def normal(shape=(B,)):
        return random.normal(next(keys), shape, jnp.float32)

    def uni(lo, hi, shape=(B,)):
        return uniform(next(keys), shape, lo, hi)

    def log_uni(lo, hi, shape=(B,)):
        return log_uniform(next(keys), shape, lo, hi)

    d = {"V0": log_uni(0.05, 1.2), "H0": pipeline.H0 * uni(0.9, 1.1)}
    # Two errors of 5 % separate the wave speed of the drawing from the true one
    a_ratio = (1 + 0.05 * normal()) * (1 + 0.05 * normal())
    d["kap"] = 1 / jnp.clip(a_ratio, A_MIN, A_MAX)
    d["f"] = log_uni(0.012, 0.04) * jnp.clip(1 + 0.1 * normal(), 0.5, 1.5)

    # Three creep elements share the total compliance
    elastic = random.bernoulli(next(keys), rg.p_elastic, (B,))
    total = jnp.where(elastic, 0.0, log_uni(*rg.creep))
    part = -jnp.log(uni(1e-7, 1.0, (B, 3)))
    d["Ke"] = total[:, None] * part / part.sum(1, keepdims=True)
    lo = jnp.log(jnp.array([0.005, 0.1, 0.6]))
    hi = jnp.log(jnp.array([0.1, 0.6, 3.0]))
    d["te"] = jnp.exp(lo + (hi - lo) * uni(0.0, 1.0, (B, 3)))

    d["tc"], d["m"] = log_uni(0.003, 0.25), uni(0.6, 2.5)
    d["toe_t"], d["toe_d"] = draw_slow_phase(next(keys), B)
    at_valve = random.bernoulli(next(keys), rg.p_valve, (B,))
    d["sensor"] = jnp.where(at_valve, 0.0, uni(*rg.sensor))

    # Wave speed along the pipeline, linear between four locations
    knots = uni(*rg.wave, (B, 1)) * normal((B, 4))
    x = (jnp.arange(n) + 0.5) / n
    x_knots = jnp.asarray(np.linspace(0, 1, 4), jnp.float32)
    e = vmap(lambda v: jnp.interp(x, x_knots, v))(knots)
    d["e"] = e - e.mean(1, keepdims=True)

    d["features"] = draw_features(next(keys), B, rg)
    d["K"], d["s"], d["lam"], d["u"] = draw_leaks(
        next(keys), B, d["features"], d["e"]
    )
    d["ku"], d["alpha"] = uni(*rg.ku), uni(*rg.alpha)
    if rg.air[1] > 0 or rg.blockage[1] > 0:
        d["other"] = draw_other_feature(next(keys), B, d, rg)

    # The baseline signal comes from another test
    dV = random_sign(next(keys), (B,)) * uni(0.02, 0.15)
    dtc = random_sign(next(keys), (B,)) * uni(0.05, 0.30)
    base = {"V0": d["V0"] * (1 + dV), "tc": d["tc"] * (1 + dtc)}
    base["m"] = jnp.clip(d["m"] + 0.3 * normal(), 0.6, 2.5)
    base["Ke"] = d["Ke"] * jnp.exp(rg.creep_day * normal())[:, None]
    base["toe_t"], base["toe_d"] = draw_slow_phase(next(keys), B)
    d["base"] = base
    return d


def solver_inputs(d, test, pipeline, with_leaks, rg, n=N):
    """Inputs of `simulate` for the states d in the test d or d["base"]."""
    B = len(d["V0"])
    a = d["kap"] * pipeline.a
    h0 = d["H0"] * G / (a * test["V0"])
    r0 = d["f"] * pipeline.L * test["V0"] / (2 * n * pipeline.D * a)

    features = d["features"]
    kind, d_feature = features["kind"], features["d"]
    j0 = jnp.round(features["x0"] * n).astype(int)
    j1 = jnp.round(features["x1"] * n).astype(int)
    i = jnp.arange(n)
    inside = (kind[..., None] == 0) & (i >= j0[..., None]) & (i < j1[..., None])
    dia = jnp.where(inside, d_feature[..., None], 1.0).prod(1)
    nb = jnp.maximum(jnp.round(features["l"] * n), 1)
    nb = jnp.where(kind == 1, nb, 0).astype(int)

    c = jnp.zeros((B, n + 1))
    if with_leaks:  # a leak between two nodes is shared by them
        tent = 1 - jnp.abs(jnp.arange(n + 1) - d["u"][..., None] * n)
        c = (jnp.clip(tent, 0.0, 1.0) * d["lam"][..., None]).sum(1)
        c = c / (h0 ** d["alpha"])[:, None]

    te = d["te"] * n
    p = {
        "b": (1 + d["e"]) * dia**-2,
        "r": r0[:, None] * (1 + d["e"]) * dia**-5,
        "h0": h0,
        "c": c,
        "gam_e": test["Ke"] / (te + 1),
        "a_e": 1 / (te + 1),
        "tc": test["tc"] * n,
        "m": test["m"],
        "toe_t": test["toe_t"] * n,
        "toe_d": test["toe_d"],
        "sens": d["sensor"] * n,
        "j0": jnp.where(kind == 1, j0, 0),
        "nb": nb,
        "yb": d_feature**2,
        "rb": r0[:, None] / d_feature,
    }
    if rg.ku[1] > 0:
        p["ku"] = d["ku"]
    if rg.alpha != (0.5, 0.5):
        p["alpha"] = d["alpha"]
    if "other" in d:
        u, size = d["other"]["u"][:, None], d["other"]["size"][:, None]
        if rg.air[1] > 0:
            # storage in units of the valve flow, the head a V0 / g and a step
            tent = jnp.clip(1 - jnp.abs(jnp.arange(n + 1) - u * n), 0.0, 1.0)
            head = (d["H0"] + ATM)[:, None]
            p["air"] = tent * size * n * (a**2)[:, None] / (G * 1.2 * head)
            p["atm"] = ATM * G / (a * test["V0"])
        else:
            p["r"] = p["r"] + (i == jnp.floor(u * n)) * size
    return p


def targets(d):
    """Maps over the bins of the pipeline that the network learns.

    `leaks` (B, 4, bins) marks the leaks of each class of the flow ratio, the
    last one the large leaks. `near` (B, bins) marks the bins with a leak
    within TOL. `features` (B, 3, bins) marks increases and decreases of the
    impedance and side branches.
    """
    s, lam, features = d["s"], d["lam"], d["features"]
    bins = jnp.arange(NUM_BINS)
    there = lam > 0
    at_bin = jnp.floor(jnp.nan_to_num(s) * NUM_BINS)[..., None] == bins
    at_bin = at_bin & there[..., None]  # (B, 3, bins)
    c = jnp.log(jnp.maximum(lam, 1e-3))
    c = jnp.searchsorted(jnp.asarray(FLOW_CLASSES, jnp.float32), c)
    in_class = c[..., None, None] == jnp.arange(4)[:, None]
    leaks = (at_bin[:, :, None] & in_class).any(1)

    centers = (bins + 0.5) / NUM_BINS
    gap = jnp.abs(jnp.nan_to_num(s, nan=9.0)[..., None] - centers)
    near = (gap <= TOL).any(1)

    # a section that begins at the reservoir reflects only at its other end
    a = jnp.floor(features["x0"][..., None] * NUM_BINS) == bins
    a = a & (features["x0"] > 0)[..., None]
    b = jnp.floor(features["x1"][..., None] * NUM_BINS) == bins
    narrow = (features["d"] < 1)[..., None]
    section = (features["kind"] == 0)[..., None]
    increase = (section & (narrow & a | ~narrow & b)).any(1)
    decrease = (section & (narrow & b | ~narrow & a)).any(1)
    branch = ((features["kind"] == 1)[..., None] & a).any(1)
    features = jnp.stack([increase, decrease, branch], 1)
    return {"leaks": leaks, "near": near, "features": features}


def simulate_samples(
    key, B, pipeline, num_base, rg, n=N, T=T_NET, dtype=jnp.float32
):
    """Draw and simulate B samples, the first num_base with a baseline signal.

    The heads `h` (2, B, steps) of the test and of the baseline test are
    normalized by the true Joukowsky head. A sample is `valid` if its head
    stays above -8 m, where column separation would occur.
    """
    d = draw_states(key, B, pipeline, rg, n)
    p = solver_inputs(d, d, pipeline, True, rg, n)
    p_base = solver_inputs(d, d["base"], pipeline, False, rg, n)
    p = jax.tree.map(lambda x, y: jnp.concatenate([x, y[:num_base]]), p, p_base)
    p = jax.tree.map(
        lambda x: x.astype(dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x,
        p,
    )
    # cover T values at the fastest wave speed of both tests
    t_end = ((T0 + T / STEPS) / A_MIN + rg.shift + rg.sensor[1]) * 1.04
    max_nb = int(round((rg.branch_l[1] + 0.005) * n))
    h, low = simulate(p, int(np.ceil(t_end * n)) + 2, max_nb)

    h = h.T
    dH = d["kap"] * pipeline.a / G * jnp.stack([d["V0"], d["base"]["V0"]])
    low = low * jnp.concatenate([dH[0], dH[1, :num_base]])
    ok = jnp.isfinite(h).all(1) & (low > -8.0)
    ok_base = jnp.pad(ok[B:], (0, B - num_base), constant_values=True)
    h_base = jnp.pad(h[B:], ((0, B - num_base), (0, 0)))
    has_base = jnp.arange(B) < num_base
    return {
        "h": jnp.nan_to_num(jnp.stack([h[:B], h_base])),
        "V0": d["V0"],
        "V0_base": jnp.where(has_base, d["base"]["V0"], d["V0"]),
        "H0": d["H0"],
        "has_base": has_base,
        "valid": ok[:B] & ok_base,
        "states": d,
        "targets": targets(d),
    }


def ar1_noise(key, phi, T):
    """Noise (B, T, 2) of unit variance that starts from rest."""
    w = random.normal(key, (T, len(phi), 2), jnp.float32)
    w = w * jnp.sqrt(1 - phi**2)[:, None]

    def step(e, w):
        e = phi[:, None] * e + w
        return e, e

    _, e = jax.lax.scan(step, jnp.zeros((len(phi), 2)), w)
    return e.transpose(1, 0, 2)


def measure(key, h, d, pipeline, rg, n=N, T=T_NET):
    """Test signal and baseline signal (B, T, 2).

    The time origin is the arrival of the closure at the sensor with an offset
    of up to `rg.shift`, and the time axis is that of the drawing. Gain, wave
    speed of the baseline test, colored noise, power-line noise and
    quantization are drawn anew in every call. Also returns the noise level of
    the test.
    """
    keys = iter(random.split(key, 20))
    B, num_steps, kap = *h.shape[1:], d["kap"]

    def uni(lo, hi, shape=(B, 1)):
        return uniform(next(keys), shape, lo, hi)

    shift = d["sensor"][:, None] + uni(-rg.shift, rg.shift, (B, 2))
    noise = jnp.exp(uni(np.log(1e-3), np.log(2e-2)))
    phi = uni(0.0, 0.9, (B,))
    gain = 1 + 0.02 * random.normal(next(keys), (B, 2), jnp.float32)
    one = jnp.ones((B, 1))
    other_test = random_sign(next(keys), (B, 1)) * uni(0.0, 0.04)
    stretch = jnp.concatenate([one, 1 + other_test], 1)
    ratio = jnp.concatenate([one, jnp.exp(uni(np.log(0.5), np.log(3.0)))], 1)

    # Heads at the times of the signal
    t = T0 + jnp.arange(T) / STEPS
    pos = (t[:, None] * kap[:, None, None] + shift[:, None]) * stretch[:, None]
    pos = jnp.clip(pos * n, 0.0, num_steps)  # (B, T, 2)
    i = jnp.minimum(jnp.floor(pos), num_steps - 1).astype(int)
    w = pos - i
    h = jnp.pad(h, ((0, 0), (0, 0), (1, 0))).transpose(1, 2, 0)
    x = jnp.take_along_axis(h, i, 1) * (1 - w)
    x = x + jnp.take_along_axis(h, i + 1, 1) * w

    x = x * gain[:, None]
    x = x + (noise * ratio)[:, None] * ar1_noise(next(keys), phi, T)

    # Power-line noise behind the anti-aliasing filter
    f = random.bernoulli(next(keys), 0.5, (B, 1))
    f = jnp.where(f, 50.0, 60.0) * pipeline.tau
    hum = random.bernoulli(next(keys), 0.5, (B, 1))
    amp = jnp.where(hum, noise * uni(0.0, 1.0), 0.0)
    amp = amp / (1 + (f / (0.4 * STEPS)) ** 8)
    phase = f[:, None] * t[:, None] + uni(0.0, 1.0, (B, 2))[:, None]
    x = x + amp[:, None] * jnp.sin(2 * np.pi * phase)

    # Quantization of the converter
    jump = jnp.maximum(h[:, 1 : 41 * n // 100, 0].max(1), 1e-3)[:, None]
    lsb = (jump * uni(5e-4, 5e-3))[:, None]
    offset = uni(0.0, 1.0, (B, 2))[:, None] * lsb
    rounded = jnp.round((x + offset) / lsb) * lsb - offset
    x = jnp.where(random.bernoulli(next(keys), 0.3, (B, 1, 1)), rounded, x)
    return x * kap[:, None, None], noise[:, 0]


def joukowsky_head(V0, pipeline):
    """Joukowsky head (m) for the wave speed of the drawing."""
    return pipeline.a * V0 / G
