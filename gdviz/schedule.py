"""Cosine-annealing LR schedules for any optimizer.

A schedule is a callable ``lr(step) -> float``: hand it to an optimizer's
``lr=`` slot and the step size decays along the run instead of staying fixed.
Two shapes live here:

  - cosine_schedule(lr_max, lr_min, warmup_steps): Loshchilov & Hutter's
    cosine annealing (ICLR 2016 workshop) — a linear warmup ramp followed by
    a half-cosine decay from ``lr_max`` down to ``lr_min``. The classic
    "anneal then restart" schedule; the warmup keeps early steps small while
    the optimizer's moment estimates are still garbage.
  - step_decay_schedule(lr_init, decay_factor, every): the older constant-
    then-drop shape — ``lr_init * decay_factor ** (step // every)``. Kept as
    the contrast: a schedule with no smoothness at all, useful for pinning
    that cosine annealing's continuous decay is doing real work.

  - cosine_lr / step_decay_lr: scalar convenience wrappers (x is a list of 1);
    cosine_lr_vec is the vector form that drops into ``benchmark()``.
"""
import math

import numpy as np


def cosine_schedule(lr_max=0.1, lr_min=0.0, warmup_steps=0, total_steps=None):
    """Return an ``lr(step)`` callable following the cosine annealing curve.

    Steps ``0 .. warmup_steps-1`` ramp linearly from ``lr_max/warmup_steps``
    up to ``lr_max`` (the standard warmup: start small, grow into the full
    rate). From ``warmup_steps`` on, the rate follows a half-cosine from
    ``lr_max`` down to ``lr_min``, reaching ``lr_min`` exactly at step
    ``warmup_steps + total_steps`` — the schedule's natural end. Past that it
    stays at ``lr_min`` (no cyclical restarts here; this is one anneal).

    ``total_steps`` sets the decay span explicitly. When omitted, a run with
    warmup anneals over the warmup length (the common "warm up, then decay
    over the same horizon" recipe); a no-warmup run anneals over *one* step
    by default — pass ``total_steps`` for the real horizon there, or the rate
    collapses to ``lr_min`` almost immediately. ``warmup_steps=0`` disables
    the ramp entirely: the run starts at ``lr_max`` and decays immediately,
    which is the pure Loshchilov & Hutter shape. ``lr_min`` must be >= 0 and
    <= ``lr_max``; ``lr_max`` > 0.
    """
    if lr_max <= 0.0:
        raise ValueError(f"lr_max must be > 0, got {lr_max!r}")
    if not (0.0 <= lr_min <= lr_max):
        raise ValueError(f"lr_min must be in [0, lr_max], got {lr_min!r} vs {lr_max!r}")
    warmup_steps = int(warmup_steps)
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps!r}")
    if total_steps is not None:
        total_steps = int(total_steps)
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps!r}")

    span = total_steps if total_steps is not None else max(warmup_steps, 1)

    def lr(step):
        step = int(step)
        if warmup_steps > 0 and step < warmup_steps:
            # linear ramp: step 0 starts at lr_max/warmup_steps (never zero,
            # or the first update would be a no-op), reaching lr_max exactly
            # at the end of warmup.
            return lr_max * (step + 1) / warmup_steps
        # half-cosine from lr_max down to lr_min over one anneal period,
        # then clamped at lr_min: cosine(pi * frac) sweeps 1 -> -1 as frac
        # goes 0 -> 1, so the rate interpolates lr_max -> lr_min exactly.
        t = step - warmup_steps
        if t <= 0:
            return lr_max
        frac = min(t / span, 1.0)
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))

    return lr


def step_decay_schedule(lr_init=0.1, decay_factor=0.5, every=10):
    """Return an ``lr(step)`` callable that drops by a factor every N steps.

    The classic constant-then-drop schedule: ``lr_init * decay_factor **
    (step // every)``. ``every`` must be >= 1 and ``decay_factor`` in
    (0, 1] — a factor above 1 would grow the rate without bound, which is
    never what a decay schedule means.
    """
    if lr_init <= 0.0:
        raise ValueError(f"lr_init must be > 0, got {lr_init!r}")
    if not (0.0 < decay_factor <= 1.0):
        raise ValueError(f"decay_factor must be in (0, 1], got {decay_factor!r}")
    every = int(every)
    if every < 1:
        raise ValueError(f"every must be >= 1, got {every!r}")

    def lr(step):
        return lr_init * decay_factor ** (int(step) // every)

    return lr


def cosine_lr(f, df, x0, lr_max=0.1, steps=50, tol=1e-8, warmup_steps=0,
              lr_min=0.0):
    """Scalar gradient descent with a cosine-annealed learning rate.

    Same contract as :func:`gdviz.optim.gradient_descent` — returns
    ``(x_final, history)`` with history a list of floats starting at x0 —
    but the step size at iteration ``t`` is ``cosine_schedule(lr_max,
    lr_min, warmup_steps)(t)`` instead of a fixed ``lr``. The decay span
    defaults to the run's own ``steps`` budget (the schedule anneals exactly
    over the run), so pass ``warmup_steps`` or ``lr_min`` to shape it. On the
    plain bowl this converges like fixed-lr GD; the point is that the curve
    is testable: pin its endpoints (step 0 at ``lr_max/warmup``, the tail at
    ``lr_min``) and the warmup ramp.
    """
    sched = cosine_schedule(lr_max=lr_max, lr_min=lr_min, warmup_steps=warmup_steps,
                            total_steps=max(steps - warmup_steps, 1))
    x = float(x0)
    history = [x]
    for t in range(steps):
        g = df(x)
        if abs(g) < tol:
            break
        x -= sched(t) * g
        history.append(x)
    return x, history


def cosine_lr_vec(f, df, x0, lr_max=0.1, steps=50, tol=1e-8, warmup_steps=0,
                  lr_min=0.0):
    """Vector gradient descent with a cosine-annealed learning rate.

    Same contract as :func:`gdviz.optim.gradient_descent_vec` — returns
    ``(x_final, history)`` with history a list of arrays starting at x0 —
    but the step size at iteration ``t`` comes from
    ``cosine_schedule(lr_max, lr_min, warmup_steps)(t)``. This is the form
    that drops into ``benchmark()`` alongside the fixed-lr runners: the
    schedule shrinks the step toward zero on its own, so a run that would
    crawl at a constant lr instead finishes inside the budget. The decay span
    defaults to the run's own ``steps`` budget (the schedule anneals exactly
    over the run).
    """
    sched = cosine_schedule(lr_max=lr_max, lr_min=lr_min, warmup_steps=warmup_steps,
                            total_steps=max(steps - warmup_steps, 1))
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    history = [x.copy()]
    for t in range(steps):
        g = np.asarray(df(x), dtype=float).ravel()
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        x = x - sched(t) * g
        history.append(x.copy())
    return x, history


def step_decay_lr(f, df, x0, lr_init=0.1, steps=50, tol=1e-8,
                  decay_factor=0.5, every=10):
    """Scalar gradient descent with a constant-then-drop learning rate.

    The contrast runner for :func:`cosine_lr`: same descent loop, but the
    step size is ``step_decay_schedule(...)`` — flat until step ``every``,
    then multiplied by ``decay_factor`` forever after. Returns
    ``(x_final, history)`` like every other scalar optimizer here.
    """
    sched = step_decay_schedule(lr_init=lr_init, decay_factor=decay_factor,
                                every=every)
    x = float(x0)
    history = [x]
    for t in range(steps):
        g = df(x)
        if abs(g) < tol:
            break
        x -= sched(t) * g
        history.append(x)
    return x, history
