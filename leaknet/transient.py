"""Transient flow in a pipeline by the method of characteristics.

Many pipelines are advanced at once. The model has steady and unsteady
friction, a viscoelastic wall (Kelvin-Voigt elements, backward Euler), orifice
leaks, a valve closure, sections of another diameter and dead-end side
branches. Heads are normalized by the Joukowsky head a V0 / g, flows by the
valve flow and times by the travel time of one reach. Node 0 is the reservoir,
node N the valve, and reach i joins the nodes i and i + 1.
"""

import jax.numpy as jnp
from jax import lax


def steady_state(c, r, h0):
    """Get the steady heads (B, N + 1) and reach flows (B, N), valve open.

    With quadratic friction and orifice leaks every head is proportional to
    the head at the valve, so one march from the valve with head one gives
    the shape.
    """

    def march(carry, reach):
        h, q = carry
        r_i, c_i = reach
        h = h + r_i * q * q
        return (h, q + c_i * jnp.sqrt(h)), (h, q)

    one = jnp.ones_like(h0)
    start = (one, one / jnp.sqrt(h0))
    (top, _), (h, q) = lax.scan(march, start, (r.T, c[:, :-1].T), reverse=True)
    scale = h0 / top
    h = jnp.concatenate([h.T, one[:, None]], 1) * scale[:, None]
    return h, q.T * jnp.sqrt(scale)[:, None]


def steady_state_power(c, r, h0, alpha):
    """Get the steady state for leak flows c h^alpha by bisection."""

    def march(h_valve):
        def reach_up(carry, reach):
            h, q = carry
            r_i, c_i = reach
            h = h + r_i * q * q
            return (h, q + c_i * h**alpha), (h, q)

        start = (h_valve, jnp.sqrt(h_valve / h0))
        reaches = (r.T, c[:, :-1].T)
        (top, _), (h, q) = lax.scan(reach_up, start, reaches, reverse=True)
        return top, h, q

    lo, hi = 0 * h0 + 1e-6, h0
    for _ in range(45):
        mid = (lo + hi) / 2
        above = march(mid)[0] > h0
        lo, hi = jnp.where(above, lo, mid), jnp.where(above, mid, hi)
    _, h, q = march(lo)
    return jnp.concatenate([h.T, lo[:, None]], 1), q.T


def valve_opening(k, tc, m, toe_t, toe_d):
    """Relative opening at the steps k (n, 1).

    It drops linearly to 1 - toe_d over toe_t and then follows a power law
    over the closure time tc.
    """
    slow = 1 - toe_d * k / jnp.maximum(toe_t, 1e-9)
    x = 1 - (k - toe_t) / tc
    # the inner where keeps the derivative of the power finite after closure
    fast = jnp.clip(jnp.where(x > 0, x, 1.0), 0.0, 1.0) ** m
    fast = (1 - toe_d) * jnp.where(x > 0, fast, 0.0)
    return jnp.where(k < toe_t, slow, fast)


def from_left(x):
    return jnp.pad(x[..., :-1], [(0, 0)] * (x.ndim - 1) + [(1, 0)])


def from_right(x):
    return jnp.pad(x[..., 1:], [(0, 0)] * (x.ndim - 1) + [(0, 1)])


def simulate(p, num_steps, max_nb=10):
    """Simulate the valve closure in B pipelines for num_steps steps.

    `p` holds the impedance `b` and friction `r` of the reaches (B, N), the
    reservoir head `h0`, the closure `tc`, `m`, `toe_t`, `toe_d` and the distance
    `sens` of the sensor from the valve (B,), the creep elements `gam_e`,
    `a_e` (B, E) and the leaks `c` (B, N + 1). Side branches have a junction `j0`,
    `nb` reaches (0 for none), an admittance `yb` over that of the pipeline
    and a friction `rb` (B, J).

    Optional entries are `ku` (B,), the unsteady friction coefficient in the
    form of Vitkovsky et al. (2006), and three that belong to samples outside
    of the training ranges: `alpha` (B,), the exponent of the orifice equation,
    `air` (B, N + 1), the storage of an air pocket at the steady head, and
    `atm` (B,), the atmospheric head.

    Returns the head change at the sensor (num_steps, B) and the lowest head
    anywhere in the pipeline (B,).
    """
    b, r, h0, c = p["b"], p["r"], p["h0"], p["c"]
    (B, N), dtype = b.shape, b.dtype
    alpha, ku, air = p.get("alpha"), p.get("ku"), p.get("air")

    if alpha is None:
        h_ref, q_ref = steady_state(c, r, h0)
    else:
        h_ref, q_ref = steady_state_power(c, r, h0, alpha)

    # Reaches on the left and on the right of every node
    b_l, b_r = jnp.pad(b, ((0, 0), (1, 0))), jnp.pad(b, ((0, 0), (0, 1)))
    r_l, r_r = jnp.pad(r, ((0, 0), (1, 0))), jnp.pad(r, ((0, 0), (0, 1)))
    y = 1 / b
    y_l, y_r = jnp.pad(y, ((0, 0), (1, 0))), jnp.pad(y, ((0, 0), (0, 1)))

    # Side branches: node 0 is the junction, node nb the closed end
    nb = p["nb"]
    J, j = nb.shape[1], jnp.arange(max_nb + 1)
    yb, rb = p["yb"] * (nb > 0), p["rb"][..., None]
    at_node = (jnp.arange(N + 1) == p["j0"][..., None]) & (nb[..., None] > 0)
    at_node = at_node.astype(dtype)  # (B, J, N + 1)
    end = (j == nb[..., None]) & (nb[..., None] > 0)
    real = (j <= nb[..., None]) & (nb[..., None] > 0)

    def to_line(v):
        return jnp.einsum("bjn,bj->bn", at_node, v)

    def to_branch(x):
        return jnp.take_along_axis(x, p["j0"], 1)[..., None]

    hb_ref = jnp.where(real, to_branch(h_ref), 0.0)

    # Viscoelasticity of the wall, implicit part
    gam_e, a_e = p["gam_e"], p["a_e"]
    E = gam_e.shape[1]
    gam = gam_e.sum(1)[:, None]
    g1 = 1 + gam
    gam_b, g1_b = gam[..., None], g1[..., None]

    Y = g1 * (y_l + y_r + to_line(yb))
    leaky = c > 0

    k = jnp.arange(1, num_steps + 1, dtype=dtype)[:, None]
    opening = valve_opening(k, p["tc"], p["m"], p["toe_t"], p["toe_d"])
    opening = opening * (1 / jnp.sqrt(h0))

    # The sensor lies between two nodes
    x_s = N - p["sens"]
    k_s = jnp.clip(jnp.floor(x_s), 0, N - 1).astype(int)
    w_s = x_s - k_s

    def sensor(h):
        h0_s = jnp.take_along_axis(h, k_s[:, None], 1)[:, 0]
        h1_s = jnp.take_along_axis(h, k_s[:, None] + 1, 1)[:, 0]
        return h0_s * (1 - w_s) + h1_s * w_s

    def node_head(S, Y):
        """Solve Y h + c h^alpha = S for the head of every node."""
        wet = leaky & (S > 0)
        S_wet = jnp.where(wet, S, 1.0)
        root = (-c + jnp.sqrt(c * c + 4 * Y * S_wet)) / (2 * Y)
        h = root * root
        if alpha is not None:
            al = alpha[:, None]
            for _ in range(8):  # Newton from the orifice solution
                f = Y * h + c * h**al - S_wet
                df = Y + c * al * h ** (al - 1)
                h = jnp.maximum(h - f / df, 1e-3 * h)
        return jnp.where(wet, h, S / Y)

    def step(carry, cv):
        h, q_u, q_d, e, hb, qb_u, qb_d, eb, low, low_b, old = carry
        creep, creep_b = e.sum(1), eb.sum(1)

        # Characteristics that leave every node downstream and upstream
        fp = h + b_r * q_d - r_r * q_d * jnp.abs(q_d)
        fm = h - b_l * q_u + r_l * q_u * jnp.abs(q_u)
        if ku is not None:
            ku_ = ku[:, None]
            dq = jnp.abs(from_right(q_u) - q_d)  # change over the reach
            fp = fp - ku_ * b_r * (q_d - old["q_d"] + jnp.sign(q_d) * dq)
            fm = fm + ku_ * b_l * (
                q_u - old["q_u"] + jnp.sign(q_u) * from_left(dq)
            )
        cp, cm = from_left(fp), from_right(fm)
        add, add_b = gam * h_ref + creep, gam_b * hb_ref + creep_b

        # The same in the branches, flows times the impedance of the branch
        cpb = from_left(hb + qb_d - rb * qb_d * jnp.abs(qb_d))
        cmb = from_right(hb - qb_u + rb * qb_u * jnp.abs(qb_u))

        # Heads of the nodes, then of the valve and of the reservoir
        S = (cp + add) * y_l + (cm + add) * y_r
        S = S + to_line((cmb[..., 0] + add_b[..., 0]) * yb)
        Y_new = Y
        if air is not None:  # polytropic pocket, backward Euler
            atm = p["atm"][:, None]
            ratio = (h_ref + atm) / jnp.maximum(h + atm, 0.05 * atm)
            store = air * ratio ** (1 + 1 / 1.2)
            S, Y_new = S + store * h, Y + store
        h_new = node_head(S, Y_new)
        C = cp[:, N] + add[:, N]
        bv, flowing = b[:, N - 1] * cv, (cv > 0) & (C > 0)
        root = jnp.sqrt(bv * bv + 4 * g1[:, 0] * jnp.where(flowing, C, 1.0))
        root = (-bv + root) / (2 * g1[:, 0])
        h_valve = jnp.where(flowing, root * root, C / g1[:, 0])
        h_new = h_new.at[:, N].set(h_valve).at[:, 0].set(h0)

        hb_new = (cpb + cmb + 2 * add_b) / (2 * g1_b)
        hb_new = jnp.where(end, (cpb + add_b) / g1_b, hb_new)
        hb_new = jnp.where(j == 0, to_branch(h_new), hb_new) * real

        # Flows
        v = gam * (h_new - h_ref) - creep
        q_u_new, q_d_new = (cp - v - h_new) * y_l, (h_new - cm + v) * y_r
        v_b = gam_b * (hb_new - hb_ref) - creep_b
        qb_u_new = (cpb - v_b - hb_new) * (real & (j > 0))
        qb_d_new = (hb_new - cmb + v_b) * (real & ~end)

        # Elements of the wall
        dh, dhb = (h_new - h_ref)[:, None], (hb_new - hb_ref)[:, None]
        e = (1 - a_e)[..., None] * e + (a_e * gam_e)[..., None] * dh
        eb = (1 - a_e)[..., None, None] * eb
        eb = eb + (a_e * gam_e)[..., None, None] * dhb

        if ku is not None:
            old = {"q_d": q_d, "q_u": q_u}
        low, low_b = jnp.minimum(low, h_new), jnp.minimum(low_b, hb_new)
        carry = (h_new, q_u_new, q_d_new, e, hb_new, qb_u_new, qb_d_new, eb)
        return carry + (low, low_b, old), sensor(h_new)

    q_d = jnp.concatenate([q_ref, q_ref[:, -1:]], 1)
    q_u = jnp.concatenate([q_ref[:, :1], q_ref], 1)
    old = {} if ku is None else {"q_d": q_d, "q_u": q_u}
    e = jnp.zeros((B, E, N + 1), dtype)
    eb = jnp.zeros((B, E, J, max_nb + 1), dtype)
    q0 = jnp.zeros_like(hb_ref)
    start = (h_ref, q_u, q_d, e, hb_ref, q0, q0, eb, h_ref, hb_ref, old)
    carry, h = lax.scan(step, start, opening)
    low, low_b = carry[8], jnp.where(real, carry[9], jnp.inf)
    return h - sensor(h_ref), jnp.minimum(low.min(1), low_b.min((1, 2)))
