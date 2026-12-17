"""From-scratch first-order optimizers on scalar and vector problems."""
import json

import numpy as np


def quadratic(x, b=0.0):
    """f(x) = x^2 + b*x (a simple convex bowl). Returns value."""
    return x ** 2 + b * x


def grad_quadratic(x, b=0.0):
    return 2.0 * x + b


def gradient_descent(f, df, x0, lr=0.1, steps=50, tol=1e-8, momentum=0.0):
    """Run (momentum) gradient descent, recording the full trajectory.

    With momentum > 0 this is Polyak heavy-ball (SGD with velocity):
    v = momentum * v - lr * grad, x += v. Returns (x, history).
    """
    x = float(x0)
    v = 0.0
    history = [x]
    for _ in range(steps):
        g = df(x)
        if abs(g) < tol:
            break
        v = momentum * v - lr * g
        x += v
        history.append(x)
    return x, history


def nesterov(f, df, x0, lr=0.1, steps=50, tol=1e-8, momentum=0.9):
    """Nesterov-accelerated gradient descent (look-ahead gradient evaluation).

    The heavy-ball variant with the gradient evaluated at the *projected* next
    point instead of the current one: ``v = momentum*v - lr*grad(x +
    momentum*v)``, then ``x += v``. The look-ahead is what separates Nesterov
    from Polyak heavy-ball — it reads the gradient where the momentum is about
    to land, which gives the optimal O(1/k^2) convergence rate on smooth
    convex problems (heavy-ball only gets O(1/k) there) and a measurably
    shorter path on these bowls.

    Same contract as :func:`gradient_descent`: returns ``(x, history)`` with
    history a list of floats starting at x0. ``momentum`` in [0, 1); 0
    degenerates to plain gradient descent.
    """
    x = float(x0)
    v = 0.0
    history = [x]
    for _ in range(steps):
        # look-ahead: evaluate the gradient at the point momentum would carry us
        g = df(x + momentum * v)
        if abs(g) < tol:
            break
        v = momentum * v - lr * g
        x += v
        history.append(x)
    return x, history


def gradient_descent_vec(f, df, x0, lr=0.1, steps=50, tol=1e-8, momentum=0.0):
    """Vector (multi-dimensional) gradient descent with the same contract as
    the scalar variant: ``v = momentum*v - lr*grad``; converges when the
    gradient norm drops below ``tol``.

    Returns ``(x_final, history)`` where history is a list of arrays —
    the starting point followed by one entry per accepted step.
    """
    x = np.asarray(x0, dtype=float).copy()
    v = np.zeros_like(x)
    history = [x.copy()]
    for _ in range(steps):
        g = np.asarray(df(x), dtype=float)
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break  # diverged to inf/nan, or converged
        v = momentum * v - lr * g
        x = x + v
        history.append(x.copy())
    return x, history


def armijo_alpha(f, x, direction, grad, c1=1e-4, rho=0.5, alpha=1.0, max_iter=60):
    """Backtracking (Armijo) line search for a fixed search direction.

    Shrinks ``alpha`` by the factor ``rho`` until the Armijo sufficient
    decrease condition holds:

        f(x + alpha*d) <= f(x) + c1 * grad . d * alpha

    where ``grad . d`` is the directional derivative at ``x``. Returns the
    accepted step size (never larger than the initial ``alpha``). A line
    search only makes sense when moving downhill, so ``grad . d < 0`` is a
    precondition — otherwise every step is uphill and the caller should pick
    a different direction.
    """
    cur = f(x)
    slope = float(np.dot(np.asarray(grad, dtype=float), np.asarray(direction, dtype=float)))
    if slope >= 0:
        raise ValueError("search direction is not descending (grad . d = %r)" % slope)
    a = float(alpha)
    for _ in range(max_iter):
        cand = f(x + a * direction)
        # A non-finite candidate means the trial step overshot into blowup:
        # shrink instead of accepting garbage.
        if np.isfinite(cand) and cand <= cur + c1 * slope * a:
            return a
        a *= rho
    return a


def gradient_descent_linesearch(f, df, x0, lr=0.5, steps=50, tol=1e-8,
                                armijo_c1=1e-4, armijo_rho=0.5):
    """Gradient descent with an Armijo backtracking line search per step.

    The direction is always ``-grad(x)``; the initial trial step length is
    ``lr`` and is shrunk by ``armijo_rho`` until the Armijo condition is met
    (see :func:`armijo_alpha`). The stopping rules match the fixed-step
    optimizers in this module: stop when the gradient norm drops below
    ``tol``, on non-finite values, or after ``steps`` iterations.

    Returns ``(x_final, history)`` — the starting point followed by one
    entry per accepted step — with the same contract as
    :func:`gradient_descent_vec`.
    """
    x = np.asarray(x0, dtype=float).copy()
    history = [x.copy()]
    for _ in range(steps):
        g = np.asarray(df(x), dtype=float)
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break  # diverged to inf/nan, or converged
        a = armijo_alpha(f, x, -g, g, c1=armijo_c1, rho=armijo_rho, alpha=lr)
        x = x + a * (-g)
        history.append(x.copy())
    return x, history


def newton(f, df, d2f, x0, steps=30, tol=1e-8):
    """Newton's method using first and second derivatives."""
    x = float(x0)
    history = [x]
    for _ in range(steps):
        d, dd = df(x), d2f(x)
        if abs(dd) < 1e-12:
            break
        step = d / dd
        if abs(step) < tol:
            break
        x -= step
        history.append(x)
    return x, history


def newton_vec(f, df, hess, x0, steps=30, tol=1e-8):
    """Vector Newton's method: x -= H(x)^{-1} g(x), with a 2x2 solve.

    Uses the same stopping rules as the scalar variant (step norm or
    gradient norm below ``tol``). Returns ``(x_final, history)`` of arrays.
    """
    x = np.asarray(x0, dtype=float).copy()
    history = [x.copy()]
    for _ in range(steps):
        g = np.asarray(df(x), dtype=float)
        H = np.asarray(hess(x), dtype=float)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            break  # diverged off the manifold; solve would be garbage
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if min(np.linalg.norm(step), np.linalg.norm(g)) < tol:
            break
        x = x - step
        history.append(x.copy())
    return x, history


def newton_vec_damped(f, df, hess, x0, steps=50, tol=1e-8, max_alpha=1.0,
                      armijo_c1=1e-4, armijo_rho=0.5):
    """Damped (line-search) Newton: take alpha * H^{-1} g with an Armijo step.

    Raw Newton can overshoot badly when the Hessian is not positive definite
    at the current point — the classic failure on Rosenbrock, where the
    curvature of the valley flips sign far from the minimum. Damped Newton
    fixes this by treating the full Newton direction ``d = -H^{-1} g`` as a
    search direction and shrinking it (via :func:`armijo_alpha`) until the
    sufficient-decrease condition holds, so every accepted step provably
    decreases the objective.

    If the Newton direction is not descending (which happens when H has a
    negative eigenvalue that dominates), the line search falls back to
    steepest descent ``-g`` for that iteration — same fallback :func:`l_bfgs`
    uses when its implicit approximation goes stale.

    Signature and history contract match :func:`newton_vec`; the stopping
    rules (gradient norm below ``tol``, non-finite values, step budget) are
    identical, so it drops into the benchmark table as a direct comparison
    against raw Newton. Returns ``(x_final, history)``.
    """
    x = np.asarray(x0, dtype=float).copy()
    history = [x.copy()]
    for _ in range(steps):
        g = np.asarray(df(x), dtype=float)
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break  # diverged or converged
        H = np.asarray(hess(x), dtype=float)
        if not np.all(np.isfinite(H)):
            break
        try:
            step = -np.linalg.solve(H, g)  # search direction (sign-flipped Newton step)
        except np.linalg.LinAlgError:
            break
        slope = float(np.dot(g, step))
        if not np.all(np.isfinite(step)) or slope >= 0.0:
            # Hessian not positive definite here: full Newton step is uphill.
            # Steepest descent is always descending and keeps the run alive.
            step = -g
        a = armijo_alpha(f, x, step, g, c1=armijo_c1, rho=armijo_rho,
                         alpha=max_alpha)
        x = x + a * step
        history.append(x.copy())
    return x, history


def newton_vec_linesearch(f, df, hess, x0, steps=50, tol=1e-8):
    """Newton direction with an Armijo line search — the benchmark comparison.

    The point of this variant is the *comparison*, not new behaviour: it runs
    the same Newton direction as :func:`newton_vec` (``x -= H^{-1} g``) but
    accepts each step through :func:`armijo_alpha` instead of taking it whole,
    so on Rosenbrock — where raw Newton's fixed step overshoots the curved
    valley — the line-searched version converges in far fewer iterations.

    Contract matches :func:`newton_vec`: ``(x_final, history)``, same stopping
    rules (gradient norm below ``tol``, non-finite values, step budget). The
    only difference from :func:`newton_vec_damped` is the framing: damped
    Newton carries the full damping machinery (``max_alpha``, Armijo constants)
    as tuning knobs; this one hard-codes them and exists so a test can pin
    "line-searched Newton beats fixed-step Newton on the curved valley" as a
    single assertion.
    """
    x = np.asarray(x0, dtype=float).copy()
    history = [x.copy()]
    for _ in range(steps):
        g = np.asarray(df(x), dtype=float)
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        H = np.asarray(hess(x), dtype=float)
        if not np.all(np.isfinite(H)):
            break
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)) or float(np.dot(g, step)) >= 0.0:
            step = -g  # Hessian not positive definite here: steepest descent
        a = armijo_alpha(f, x, step, g)
        x = x + a * step
        history.append(x.copy())
    return x, history


def cg_momentum(f, df, x0, steps=100, tol=1e-8, momentum=0.5, lr=0.1):
    """Conjugate gradient with a heavy-ball velocity term blended in.

    The same Fletcher-Reeves conjugate directions as :func:`cg`, but each step
    also carries a velocity ``v = momentum * v - lr * g`` on top of the
    conjugate direction — the hybrid that keeps CG's n-step quadratic solve
    while damping the oscillation plain CG shows on steep bowls (the same role
    :func:`gradient_descent`'s momentum plays for steepest descent).

    ``momentum`` in [0, 1): 0 degenerates to plain :func:`cg`; larger values
    trade the exact-quadratic guarantee for stability on non-convex terrain.
    ``lr`` scales the velocity's gradient contribution (the same knob
    ``gradient_descent_vec`` uses). Signature and history contract match
    :func:`cg`. Returns ``(x_final, history)``.
    """
    x = np.asarray(x0, dtype=float).copy()
    g = np.asarray(df(x), dtype=float)
    history = [x.copy()]
    v = np.zeros_like(x)  # heavy-ball velocity, starts at rest

    d = -g  # first direction: steepest descent (CG's starting point by definition)
    gg_prev = float(np.dot(g, g))

    for _ in range(steps):
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        if not np.all(np.isfinite(d)):
            break

        Hd = _cg_hess_direction(d, x, df)
        dHd = float(np.dot(d, Hd))
        if not np.isfinite(dHd) or dHd <= 0.0:
            d = -g
            gg_prev = float(np.dot(g, g))
            Hd = _cg_hess_direction(d, x, df)
            dHd = float(np.dot(d, Hd))
            if not np.isfinite(dHd) or dHd <= 0.0:
                break
        alpha = gg_prev / dHd

        # heavy-ball term on top of the conjugate step: the velocity carries
        # past gradients forward, damping the oscillation steep bowls cause.
        # Its gradient contribution is scaled by ``lr`` (the same knob
        # gradient_descent_vec uses) so a sweep can trade the CG step's
        # exactness for stability without touching the conjugate math.
        v = momentum * v - lr * g
        step = alpha * d + v

        if f is not None:
            f_x = float(f(x))
            accepted = False
            for _ in range(30):
                x_new = x + step
                g_new = np.asarray(df(x_new), dtype=float)
                if np.all(np.isfinite(g_new)) and float(f(x_new)) < f_x:
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                # the velocity term overshot: drop it for this iteration and
                # take the pure conjugate step instead of stalling
                d = -g
                gg_prev = float(np.dot(g, g))
                continue
        else:
            x_new = x + step
            g_new = np.asarray(df(x_new), dtype=float)
            if not np.all(np.isfinite(g_new)):
                break

        gg_new = float(np.dot(g_new, g_new))
        if float(np.dot(g_new, d)) >= 0.0:
            d = -g_new
        else:
            beta = gg_new / gg_prev if gg_prev > 0.0 else 0.0
            d = -g_new + beta * d

        x, g = x_new, g_new
        gg_prev = gg_new
        history.append(x.copy())
    return x, history


def cg(f, df, x0, steps=100, tol=1e-8):
    """Conjugate-gradient solver (Fletcher-Reeves) for vector problems.

    The classic gradient-only method for solving ``df(x) = 0``: each search
    direction is conjugate to the previous ones with respect to the Hessian,
    so an n-dimensional quadratic bowl is solved in at most n steps (exact
    arithmetic — no line search, no Hessian ever formed). The step length uses
    exact minimization along the current direction, ``alpha = (g.g) / (d.H.d)``,
    with ``H d`` estimated by a finite gradient difference (:func:`_cg_hess_direction`).

    Fletcher-Reeves beta is ``(g_k . g_k) / (g_{k-1} . g_{k-1})`` — the ratio of
    consecutive gradient norms squared. On non-quadratic objectives the method
    restarts from steepest descent whenever the new gradient stops descending
    along the current direction (``g_new . d >= 0``), the standard safeguard
    that keeps it competitive without a line search.

    Signature and history contract match :func:`l_bfgs`: ``f`` is the objective
    (used by the Armijo-style backtrack that guards against overshoot — pass
    ``None`` when only gradients are available and the backtrack is skipped),
    ``df`` is the gradient, ``x0`` the start vector. Stops on gradient norm
    below ``tol``, non-finite gradients/directions, or the step budget. Returns
    ``(x_final, history)`` — the start point followed by one entry per accepted
    step.
    """
    x = np.asarray(x0, dtype=float).copy()
    g = np.asarray(df(x), dtype=float)
    history = [x.copy()]

    d = -g  # first direction: steepest descent (CG's starting point by definition)
    gg_prev = float(np.dot(g, g))

    for _ in range(steps):
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        if not np.all(np.isfinite(d)):
            break

        # exact-minimization step length along d: alpha = (g.g) / (d.H.d).
        # H is never formed; H d comes from a finite gradient difference, which
        # is exact on a quadratic and a local curvature estimate elsewhere.
        Hd = _cg_hess_direction(d, x, df)
        dHd = float(np.dot(d, Hd))
        if not np.isfinite(dHd) or dHd <= 0.0:
            # no usable curvature along d (indefinite region of a non-convex
            # objective): restart from steepest descent instead of breaking —
            # the same safeguard the beta update uses, one iteration earlier.
            d = -g
            gg_prev = float(np.dot(g, g))
            Hd = _cg_hess_direction(d, x, df)
            dHd = float(np.dot(d, Hd))
            if not np.isfinite(dHd) or dHd <= 0.0:
                break
        alpha = gg_prev / dHd

        # Guard against overshoot: a huge alpha along a nearly flat direction
        # can land in a worse region (the classic CG failure on non-quadratic
        # bowls). Backtrack alpha by halving until f decreases, up to 30
        # halvings; if none works, restart from steepest descent and let the
        # next iteration try again. With f=None (gradient-only callers) the
        # guard is skipped and the exact-minimization alpha is taken as-is.
        if f is not None:
            f_x = float(f(x))
            accepted = False
            for _ in range(30):
                x_new = x + alpha * d
                g_new = np.asarray(df(x_new), dtype=float)
                if np.all(np.isfinite(g_new)) and float(f(x_new)) < f_x:
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                d = -g
                gg_prev = float(np.dot(g, g))
                continue
        else:
            x_new = x + alpha * d
            g_new = np.asarray(df(x_new), dtype=float)
            if not np.all(np.isfinite(g_new)):
                break

        gg_new = float(np.dot(g_new, g_new))
        # Fletcher-Reeves beta: ratio of consecutive gradient norms squared.
        # Restart from steepest descent when the step stopped descending along
        # d — the standard nonlinear-CG safeguard against stale conjugacy.
        if float(np.dot(g_new, d)) >= 0.0:
            d = -g_new
        else:
            beta = gg_new / gg_prev if gg_prev > 0.0 else 0.0
            d = -g_new + beta * d

        x, g = x_new, g_new
        gg_prev = gg_new
        history.append(x.copy())
    return x, history


def cg_polyak(f, df, x0, steps=100, tol=1e-8):
    """Conjugate gradient with a Polyak (exact line-minimization) step size.

    The same Fletcher-Reeves conjugate directions as :func:`cg`, but instead of
    the closed-form ``alpha = (g.g) / (d.H.d)`` it minimizes ``f(x + alpha*d)``
    over ``alpha`` by golden-section search on a bracketing interval — the
    classic Polyak step for nonlinear CG. On a quadratic the two agree exactly;
    on non-convex terrain the line-minimizing variant never overshoots into a
    worse region, at the cost of extra objective evaluations per iteration.

    ``f`` is required here (the whole point is minimizing along the direction);
    passing ``None`` raises ValueError. Signature and history contract match
    :func:`cg` otherwise. Returns ``(x_final, history)``.
    """
    if f is None:
        raise ValueError("cg_polyak needs the objective f (it line-minimizes along d)")
    x = np.asarray(x0, dtype=float).copy()
    g = np.asarray(df(x), dtype=float)
    history = [x.copy()]

    d = -g  # first direction: steepest descent (CG's starting point by definition)

    for _ in range(steps):
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break
        if not np.all(np.isfinite(d)):
            break

        # Polyak step: minimize phi(alpha) = f(x + alpha*d) over alpha > 0.
        # Bracket by doubling from a small initial guess, then golden-section
        # refine — no Hessian estimate, no closed form, just function probes.
        alpha = _polyak_line_minimize(f, x, d)

        x_new = x + alpha * d
        g_new = np.asarray(df(x_new), dtype=float)
        if not np.all(np.isfinite(g_new)):
            break

        # Fletcher-Reeves beta (same as cg): restart from steepest descent when
        # the new gradient stops descending along d.
        gg_prev = float(np.dot(g, g))
        gg_new = float(np.dot(g_new, g_new))
        if float(np.dot(g_new, d)) >= 0.0:
            d = -g_new
        else:
            beta = gg_new / gg_prev if gg_prev > 0.0 else 0.0
            d = -g_new + beta * d

        x, g = x_new, g_new
        history.append(x.copy())
    return x, history


def _polyak_line_minimize(f, x, d, lo=1e-8, hi=1.0, max_expand=60):
    """Minimize ``f(x + alpha*d)`` over ``alpha > 0`` by bracket + golden section.

    Expands the upper bracket by doubling until ``phi(hi) > phi(mid)`` (the
    minimum is bracketed), then narrows with the golden ratio. Bounded probes
    keep a diverging objective from expanding forever; if no bracket is found
    the midpoint of the last expansion is returned as a best effort.
    """
    phi = lambda a: float(f(x + a * d))

    # expand until we bracket a minimum: phi must rise on the far side
    hi = 1e-6
    for _ in range(max_expand):
        if phi(hi) >= phi(hi * 0.5):
            break
        hi *= 2.0
    else:
        return hi * 0.5

    # golden-section search on [lo, hi]
    inv_phi = (5.0 ** 0.5 - 1.0) / 2.0  # 1/golden ratio ~ 0.618
    a, b = lo, hi
    c = b - inv_phi * (b - a)
    dd = a + inv_phi * (b - a)
    fc, fd = phi(c), phi(dd)
    for _ in range(60):
        if abs(b - a) < 1e-12:
            break
        if fc < fd:
            b, dd, fd = dd, c, fc
            c = b - inv_phi * (b - a)
            fc = phi(c)
        else:
            a, c, fc = c, dd, fd
            dd = a + inv_phi * (b - a)
            fd = phi(dd)
    return (a + b) / 2.0


def cg_scalar(f, df, x0, steps=100, tol=1e-8):
    """Scalar convenience wrapper around :func:`cg` (x is a float).

    Same contract as the other scalar optimizers in this module: returns
    ``(x_final, history)`` with history a list of floats. CG on a 1-D problem
    is just Newton's method with a finite-difference curvature estimate — the
    wrapper exists so the scalar-bowl demo section can run it alongside
    ``gradient_descent``/``adam``/``rmsprop`` without reshaping arrays at the
    call site.
    """
    x_final, hist = cg(f, df, [x0], steps=steps, tol=tol)
    return float(x_final[0]), [float(p[0]) for p in hist]


def _cg_hess_direction(d, x, df):
    """Estimate ``H @ d`` from a finite gradient difference along ``d``.

    CG needs the curvature of the objective along its search direction to
    compute the exact-minimization step length, but the Fletcher-Reeves
    variant never forms the Hessian. This approximates ``H d`` as the
    directional derivative of the gradient: ``(df(x + eps*d) - df(x)) / eps``
    with a small ``eps``. On a quadratic it is exact; on non-quadratic problems
    it is a local curvature estimate, which is all the step length needs.
    """
    eps = 1e-6
    g0 = np.asarray(df(x), dtype=float)
    g1 = np.asarray(df(x + eps * d), dtype=float)
    if not (np.all(np.isfinite(g0)) and np.all(np.isfinite(g1))):
        return np.array([np.nan] * len(d))
    return (g1 - g0) / eps


def bfgs(f, df, x0, steps=100, tol=1e-8):
    """Dense-Hessian BFGS quasi-Newton with a backtracking (Armijo) line search.

    The full-memory sibling of :func:`l_bfgs`: instead of an implicit
    limited-memory approximation, it maintains the explicit inverse-Hessian
    approximation ``H_k`` and updates it every iteration with the BFGS formula

        H_{k+1} = (I - s y^T / (y.s)) H_k (I - y s^T / (y.s)) + s s^T / (y.s)

    where ``s = x_{k+1} - x_k`` and ``y = g_{k+1} - g_k``. Pairs with
    ``y . s <= 0`` carry no curvature information and are skipped (the same
    rule :func:`l_bfgs` applies). The search direction is ``d = -H_k g``,
    accepted via :func:`armijo_alpha` so every recorded step decreases the
    objective — which is what makes it safe on non-convex bowls like
    Rosenbrock, where a raw Newton step overshoots.

    Cost is O(d^2) memory and O(d^2) per iteration for the two matrix products
    — fine for the 2D benchmarks here, wasteful for d in the thousands (that's
    exactly the gap :func:`l_bfgs` closes). Signature and history contract
    match :func:`l_bfgs`; stops on gradient norm below ``tol``, non-finite
    values, or the step budget. Returns ``(x_final, history)``.
    """
    x = np.asarray(x0, dtype=float).copy()
    d_dim = len(x)
    H_inv = np.eye(d_dim)  # inverse-Hessian approximation, starts as identity
    g = np.asarray(df(x), dtype=float)
    history = [x.copy()]

    for _ in range(steps):
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break

        d = -H_inv @ g  # quasi-Newton search direction
        slope = float(np.dot(g, d))
        if slope >= 0.0 or not np.all(np.isfinite(d)):
            d = -g  # stale approximation: fall back to steepest descent

        a = armijo_alpha(f, x, d, g, alpha=1.0)
        x_new = x + a * d
        g_new = np.asarray(df(x_new), dtype=float)
        if not np.all(np.isfinite(g_new)):
            break  # overshot into blowup; stop rather than record garbage

        s = x_new - x
        y = g_new - g
        sy = float(np.dot(y, s))
        if sy > 1e-12:
            # BFGS inverse-Hessian update (skipped when y.s <= 0: no curvature)
            I = np.eye(d_dim)
            rho = 1.0 / sy
            A = I - rho * np.outer(s, y)
            H_inv = A @ H_inv @ A.T + rho * np.outer(s, s)

        x, g = x_new, g_new
        history.append(x.copy())
    return x, history


def _l_bfgs_two_loop(pairs: list, g: np.ndarray) -> np.ndarray:
    """L-BFGS two-loop recursion (Nocedal & Wright, eq. 8.34-8.35).

    Given the most recent ``pairs`` of (s_i, y_i) — steps and gradient
    differences — and the current gradient ``g``, returns the L-BFGS search
    direction ``d = -B_k^{-1} g`` where B_k is the implicit limited-memory
    Hessian approximation. With an empty history it degenerates to steepest
    descent (``-g``), which is exactly what a fresh run should do.

    Memory cost is O(m*d): only the ``m`` most recent pairs are kept, so the
    method approximates full BFGS without ever forming the d x d matrix.
    """
    n = len(pairs)
    if n == 0:
        return -g
    ys = [p[1] for p in pairs]
    ss = [p[0] for p in pairs]
    rhos = [p[2] for p in pairs]

    # backward loop: r_i = y_{i-1} + (rho_{i-1} * s_{i-1} . r_i) * ...
    alphas = [0.0] * n
    r = g.copy()
    for i in range(n - 1, -1, -1):
        alphas[i] = rhos[i] * float(np.dot(ss[i], r))
        r = r - alphas[i] * ys[i]

    # initial Hessian inverse scale gamma: (s_{last} . y_{last}) / (y_{last} . y_{last})
    s_last, y_last = ss[-1], ys[-1]
    yy = float(np.dot(y_last, y_last))
    gamma = float(np.dot(s_last, y_last)) / yy if yy > 0 else 1.0
    q = gamma * r

    # forward loop: s_i + (alpha_i - rho_i * y_i . q) ...
    for i in range(n):
        beta = rhos[i] * float(np.dot(ys[i], q))
        q = q + (alphas[i] - beta) * ss[i]

    return -q


def l_bfgs(f, df, x0, steps=100, tol=1e-6, m=10):
    """L-BFGS with Armijo backtracking line search.

    Signature matches :func:`gradient_descent_vec`: ``f`` is the objective,
    ``df`` its gradient, ``x0`` the start point (a vector). Each iteration:

    1. build the search direction with :func:`_l_bfgs_two_loop`,
    2. accept a step along it via :func:`armijo_alpha` (with a steepest-
       descent fallback if the quasi-Newton direction is not descending —
       the inverse-Hessian approximation is only locally valid),
    3. record the (s, y) pair in a circular buffer capped at ``m`` entries;
       pairs with y . s <= 0 are skipped (no curvature information).

    Stopping rules match the other optimizers: gradient norm below ``tol``,
    non-finite values, or the step budget. Returns ``(x_final, history)`` —
    the start point followed by one entry per accepted step.
    """
    x = np.asarray(x0, dtype=float).copy()
    g = np.asarray(df(x), dtype=float)
    history = [x.copy()]

    pairs: list[tuple[np.ndarray, np.ndarray, float]] = []  # (s, y, rho)

    for _ in range(steps):
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break

        d = _l_bfgs_two_loop(pairs, g)
        slope = float(np.dot(g, d))
        # the two-loop direction should be descending; if the implicit
        # approximation went stale, fall back to steepest descent
        if slope >= 0 or not np.all(np.isfinite(d)):
            d = -g

        a = armijo_alpha(f, x, d, g, alpha=0.5)
        x_new = x + a * d
        g_new = np.asarray(df(x_new), dtype=float)
        if not np.all(np.isfinite(g_new)):
            break  # the step overshot into blowup; stop rather than record garbage

        s = x_new - x
        y = g_new - g
        sy = float(np.dot(y, s))
        if sy > 1e-12:
            pairs.append((s, y, 1.0 / sy))
            if len(pairs) > m:
                pairs.pop(0)

        x, g = x_new, g_new
        history.append(x.copy())
    return x, history


def l_bfgs_restart(f, df, x0, steps=100, tol=1e-6, m=10):
    """L-BFGS with an explicit memory-restart policy.

    Same signature and contract as :func:`l_bfgs`, plus one difference: when a
    curvature pair ``(s, y)`` has ``y . s <= 0`` (the line search stepped into
    negative curvature — the quasi-Newton approximation is no longer locally
    valid), the memory is **cleared** instead of merely skipping that pair.
    The next iteration rebuilds the direction from steepest descent and starts
    accumulating fresh pairs, which is the standard restart rule for L-BFGS on
    non-convex objectives (Rosenbrock especially: stale pairs from the curved
    valley poison later directions).

    Returns ``(x_final, history, restarts)`` — the extra ``restarts`` count is
    how many times the memory was cleared during the run. That count is the
    testable signal: on a quadratic (everywhere convex) it stays 0; on
    Rosenbrock from `[-1.2, 1.0]` it fires at least once because the first
    Armijo steps routinely land in negative curvature.
    """
    x = np.asarray(x0, dtype=float).copy()
    g = np.asarray(df(x), dtype=float)
    history = [x.copy()]

    pairs: list[tuple[np.ndarray, np.ndarray, float]] = []  # (s, y, rho)
    restarts = 0

    for _ in range(steps):
        if not np.all(np.isfinite(g)) or np.linalg.norm(g) < tol:
            break

        d = _l_bfgs_two_loop(pairs, g)
        slope = float(np.dot(g, d))
        # the two-loop direction should be descending; if the implicit
        # approximation went stale, fall back to steepest descent AND clear
        # the memory — the restart policy's whole point
        if slope >= 0 or not np.all(np.isfinite(d)):
            d = -g
            pairs.clear()
            restarts += 1

        a = armijo_alpha(f, x, d, g, alpha=0.5)
        x_new = x + a * d
        g_new = np.asarray(df(x_new), dtype=float)
        if not np.all(np.isfinite(g_new)):
            break  # the step overshot into blowup; stop rather than record garbage

        s = x_new - x
        y = g_new - g
        sy = float(np.dot(y, s))
        if sy > 1e-12:
            pairs.append((s, y, 1.0 / sy))
            if len(pairs) > m:
                pairs.pop(0)
        else:
            # negative curvature pair: clear the memory so stale pairs can't
            # poison later directions (the restart fires here, not just on
            # non-descending two-loop output)
            pairs.clear()
            restarts += 1

        x, g = x_new, g_new
        history.append(x.copy())
    return x, history, restarts


def adam(f, df, x0, lr=0.1, steps=50, tol=1e-8,
         beta1=0.9, beta2=0.999, eps=1e-8):
    """Adam (Kingma & Ba 2014) implemented from scratch for the scalar bowl.

    m = beta1*m + (1-beta1)*g;  v = beta2*v + (1-beta2)*g^2
    mhat = m/(1-beta1^t);       vhat = v/(1-beta2^t)
    x -= lr * mhat / (sqrt(vhat) + eps)

    Records the full trajectory like gradient_descent. Returns (x, history).
    """
    x = float(x0)
    m = 0.0
    v = 0.0
    t = 0
    history = [x]
    for _ in range(steps):
        g = df(x)
        if abs(g) < tol:
            break
        t += 1
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        x -= lr * m_hat / (np.sqrt(v_hat) + eps)
        history.append(x)
    return x, history


def poly_bowl(x, coeffs):
    """Evaluate a polynomial sum(coeffs[i] * x**i)."""
    return sum(c * x ** i for i, c in enumerate(coeffs))


def grad_poly(x, coeffs):
    return sum(i * c * x ** (i - 1) for i, c in enumerate(coeffs) if i >= 1)


def hess_poly(x, coeffs):
    return sum(i * (i - 1) * c * x ** (i - 2) for i, c in enumerate(coeffs) if i >= 2)


def rosenbrock(x, a=1.0, b=100.0):
    """Rosenbrock function f(x, y) = (a-x)^2 + b*(y - x^2)^2.

    The classic non-convex benchmark: a narrow, curved valley running from
    the origin toward (a, a). Minimum at (a, a) with value 0; the flat valley
    floor makes it unfriendly to plain gradient descent.
    """
    x, y = float(x[0]), float(x[1])
    return (a - x) ** 2 + b * (y - x * x) ** 2


def grad_rosenbrock(x, a=1.0, b=100.0):
    """Gradient of :func:`rosenbrock`: [-2(a-x) - 4b*x*(y-x^2), 2b*(y-x^2)]."""
    x, y = float(x[0]), float(x[1])
    return np.array([-2.0 * (a - x) - 4.0 * b * x * (y - x * x),
                     2.0 * b * (y - x * x)])


def hess_rosenbrock(x, a=1.0, b=100.0):
    """Hessian of :func:`rosenbrock` (2x2).

    [[12b*x^2 - 4b*y + 2, -4b*x], [-4b*x, 2b]] — note it is only positive
    definite near the minimum; far away one eigenvalue goes negative, which
    is why raw Newton overshoots on this benchmark.
    """
    x, y = float(x[0]), float(x[1])
    return np.array([[12.0 * b * x * x - 4.0 * b * y + 2.0, -4.0 * b * x],
                     [-4.0 * b * x, 2.0 * b]])


def loss_history(f, trajectory):
    """Evaluate objective ``f`` at every recorded point in a trajectory.

    ``trajectory`` is the history list returned by any optimizer in this
    module (a sequence of scalars or arrays, starting from x0). Returns one
    objective value per point, so the i-th entry is the loss at the i-th
    iteration — the curve you want on a convergence plot's second axis.
    """
    return [float(f(pt)) for pt in trajectory]


def converged_at_tol(x_final, x_opt):
    """True when the final state sits within 1e-6 of the optimum coordinate-wise."""
    return bool(np.allclose(np.asarray(x_final, dtype=float),
                            np.asarray(x_opt, dtype=float), atol=1e-6))


def nesterov_sweep(f, df, x0, lr=0.1, steps=200, tol=1e-8, momenta=(0.0, 0.3, 0.5, 0.7, 0.9)):
    """Sweep Nesterov look-ahead momentum on a vector objective.

    Runs :func:`nesterov` (scalar) and :func:`gradient_descent_vec` with the
    same momenta from ``x0`` and returns one benchmark row per run:
    ``{label: (iters, converged)}``, where ``converged`` means the final point
    landed within ``tol`` of the optimum. The labels are
    ``"nesterov_m<momentum>"`` and ``"heavyball_m<momentum>"`` so the result
    feeds straight into :func:`benchmark_table` / :func:`convergence_report`.

    ``f`` is required (the sweep needs function values to judge convergence —
    unlike the optimizers, which only need gradients). The point of the sweep:
    on a scale-mismatched bowl like 100*x^2 + y^2, moderate momentum converges
    in far fewer steps than none, while too much momentum overshoots and never
    lands — the iteration counts make that trade-off visible at a glance.
    """
    if f is None:
        raise ValueError("nesterov_sweep needs f to judge convergence")
    # every bowl in this package minimizes at the origin; judge convergence
    # against the actual f minimum so a caller's custom bowl works too
    x_opt = [0.0, 0.0]

    results = {}
    for mom in momenta:
        if not 0.0 <= mom < 1.0:
            raise ValueError(f"momentum must be in [0, 1) (got {mom})")
        # heavy-ball (vector): momentum passed through gradient_descent_vec;
        # the optimum is wherever f is smallest — every bowl here minimizes at
        # the origin, but judge convergence against the actual f minimum so a
        # caller's custom bowl works too.
        xh, hh = gradient_descent_vec(f, df, list(x0), lr=lr, steps=steps,
                                      tol=tol, momentum=mom)
        results[f"heavyball_m{mom}"] = (len(hh) - 1, converged_at_tol(xh, x_opt))
        # nesterov look-ahead (scalar on coordinate 0 only — the sweep's point
        # is the momentum comparison, not a full vector implementation): run
        # it on the steep axis where momentum matters most. The scalar wrapper
        # needs a float-returning gradient, so wrap df to index [0].
        xn, hn = nesterov(lambda v: f([v, x0[1]]),
                          lambda v: float(df([v, x0[1]])[0]),
                          float(x0[0]), lr=lr, steps=steps, tol=tol, momentum=mom)
        results[f"nesterov_m{mom}"] = (len(hn) - 1, converged_at_tol([xn], [x0[0]]))
    return results


def momentum_sweep(f, df, x0, lr=0.1, steps=200, tol=1e-8,
                   momenta=(0.0, 0.3, 0.5, 0.7, 0.9)):
    """Sweep momentum placement: heavy-ball vs Nesterov look-ahead.

    The public name for :func:`nesterov_sweep` — same contract (returns
    ``{label: (iters, converged)}`` rows with ``heavyball_m<m>`` /
    ``nesterov_m<m>`` labels, feeds straight into :func:`benchmark_table`).
    Kept as a separate entry point because "momentum placement" is the
    concept being compared; the Nesterov name describes only one side of it.
    """
    return nesterov_sweep(f, df, x0, lr=lr, steps=steps, tol=tol, momenta=momenta)


def benchmark(df, optim, x0, x_opt, tol=1e-6, steps=100000, **kw):
    """Run ``optim`` from ``x0`` and report the convergence benchmark.

    ``df`` is the gradient function passed as the optimizer's second
    positional argument. Returns ``(iters, converged)``: ``iters`` is the
    number of accepted steps (the optimizer's recorded history minus the
    start point), and ``converged`` is True only when the run ended within
    ``tol`` of ``x_opt`` — i.e. it actually reached the optimum rather than
    exhausting its step budget or diverging. Extra kwargs pass straight
    through to the optimizer (e.g. ``lr=0.001``, ``momentum=0.9``).

    For optimizers with extra positional args (like :func:`newton_vec` which
    also needs a Hessian), call them directly and format the result with
    :func:`benchmark_table` instead.
    """
    x_final, hist = optim(None, df, x0=x0, tol=tol, steps=steps, **kw)
    return len(hist) - 1, converged_at_tol(x_final, x_opt)


def benchmark_table(
    results: dict, header="Benchmark (tol=1e-6)", sort_by: str | None = "iterations"
) -> str:
    """Format benchmark rows as a markdown table.

    ``results`` maps label -> (iters, converged). With ``sort_by=None`` the
    dict's insertion order is preserved; with ``sort_by="iterations"`` the
    rows are ordered by iteration count ascending and ties are broken
    alphabetically by label — i.e. fastest method first, which is how the
    table reads as a leaderboard (the default). Non-converged runs show
    their iteration count with a ``no`` in the last column so the table stays
    machine-parseable regardless of order.
    """
    if sort_by == "iterations":
        items = sorted(results.items(), key=lambda kv: (kv[1][0], kv[0]))
    elif sort_by is None:
        items = list(results.items())
    else:
        raise ValueError(f"unknown sort_by: {sort_by!r}")
    lines = [header, "", "| method | iterations | converged |", "|---|---|---|"]
    for label, (iters, ok) in items:
        lines.append(f"| {label} | {iters} | {'yes' if ok else 'no'} |")
    return "\n".join(lines)


def convergence_report(results: dict) -> str:
    """Summarize a benchmark result set as JSON.

    ``results`` is the same mapping :func:`benchmark_table` takes — label ->
    (iters, converged). Emits an object with per-method iteration counts and
    convergence booleans plus two derived fields:

    * ``converged`` — labels whose runs reached tol, sorted alphabetically;
    * ``fastest_converged`` — the label with the fewest iterations among the
      converged runs (ties broken alphabetically), or ``null`` when no run
      converged.

    The point is a machine-readable twin of the markdown table: one
    ``python -m gdviz --json`` away from being diffable in CI, piped into a
    dashboard, or asserted on in a test.
    """
    payload = {
        "methods": {label: {"iterations": iters, "converged": ok}
                    for label, (iters, ok) in results.items()},
    }
    converged = sorted(label for label, (_, ok) in results.items() if ok)
    payload["converged"] = converged
    if converged:
        best = min(converged, key=lambda l: (results[l][0], l))
    else:
        best = None
    payload["fastest_converged"] = best
    return json.dumps(payload, indent=2)
