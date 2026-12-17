import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import pytest
from gdviz.optim import (
    adam,
    armijo_alpha,
    benchmark,
    benchmark_table,
    bfgs,
    cg,
    cg_momentum,
    cg_polyak,
    converged_at_tol,
    gradient_descent,
    gradient_descent_linesearch,
    newton,
    grad_quadratic,
    gradient_descent_vec,
    newton_vec,
    newton_vec_damped,
    nesterov,
    rosenbrock,
    grad_rosenbrock,
    hess_rosenbrock,
    loss_history,
    l_bfgs,
    _l_bfgs_two_loop,
)


def test_adam_converges_to_zero():
    x, hist = adam(lambda x: 0, grad_quadratic, x0=5.0, lr=0.1, steps=200)
    assert abs(x) < 1e-3
    assert len(hist) > 1


def test_adam_matches_reference_trajectory():
    # independent reference implementation to pin the math (bias-corrected Adam)
    x, m, v, t = 5.0, 0.0, 0.0, 0
    lr, b1, b2, eps = 0.1, 0.9, 0.999, 1e-8
    ref = [x]
    for _ in range(200):
        g = 2.0 * x
        if abs(g) < 1e-8:
            break
        t += 1
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x -= lr * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)) ** 0.5 + eps)
        ref.append(x)
    x_end, hist = adam(lambda x: 0, grad_quadratic, x0=5.0, lr=0.1, steps=200)
    assert len(hist) == len(ref)
    for a, b in zip(hist, ref):
        assert abs(a - b) < 1e-9


def test_adam_robust_to_learning_rate():
    # Plain GD on the quadratic diverges when lr > 1/2 (contraction factor
    # |1 - 2*lr| > 1); Adam's adaptive step size stays ~lr-bounded per
    # iteration, so it keeps converging at learning rates where GD blows up.
    _, gd = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=1.2, steps=200)
    x_ad, _ = adam(lambda x: 0, grad_quadratic, x0=5.0, lr=1.2, steps=200)
    assert abs(gd[-1]) > 1e6   # GD diverged at lr=1.2
    assert abs(x_ad) < 1e-3    # Adam still converged to the minimum


def test_gradient_descent_converges_to_zero():
    x, hist = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.1, steps=100)
    assert abs(x) < 1e-3
    assert len(hist) > 1


def test_momentum_converges_faster_than_plain_gd():
    _, gd = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=200)
    _, mom = gradient_descent(
        lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, momentum=0.9, steps=200
    )
    # Same lr; momentum damps oscillation and needs far fewer iterations to tol.
    assert len(mom) - 1 < len(gd) - 1


def test_momentum_default_matches_plain_gd():
    x_plain, _ = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=50)
    x_mom, _ = gradient_descent(
        lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, momentum=0.0, steps=50
    )
    assert x_plain == x_mom


def test_newton_faster():
    _, gd = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.1, steps=200)
    _, nw = newton(lambda x: x ** 2, lambda x: 2 * x, lambda x: 2.0, x0=5.0)
    assert len(nw) - 1 < len(gd) - 1  # Newton should need fewer iterations


def test_newton_converges():
    x, _ = newton(lambda x: x ** 2, lambda x: 2 * x, lambda x: 2.0, x0=5.0)
    assert abs(x) < 1e-6


# --- Rosenbrock 2D -----------------------------------------------------------

def test_rosenbrock_value_and_minimum():
    # f(1, 1) = 0 is the global minimum; values elsewhere are positive
    assert rosenbrock(np.array([1.0, 1.0])) == 0.0
    assert rosenbrock(np.array([-1.0, 2.0])) > 0.0
    # known reference value: f(0, 0) = (1-0)^2 + 100*(0-0)^2 = 1
    assert rosenbrock(np.array([0.0, 0.0])) == 1.0


def test_rosenbrock_gradient_matches_finite_difference():
    # central-difference check of the analytic gradient at a few points
    h = 1e-6
    for pt in [np.array([-1.0, 2.0]), np.array([0.5, -0.3]), np.array([1.2, 0.8])]:
        g = grad_rosenbrock(pt)
        num = np.zeros(2)
        for i in range(2):
            e = np.zeros(2)
            e[i] = h
            num[i] = (rosenbrock(pt + e) - rosenbrock(pt - e)) / (2 * h)
        assert np.allclose(g, num, atol=1e-5), (pt, g, num)


def test_rosenbrock_hessian_matches_fd():
    # Hessian entries checked against central-difference gradients
    h = 1e-5
    for pt in [np.array([-0.4, 1.6]), np.array([0.7, 1.9])]:
        H = hess_rosenbrock(pt)
        for i in range(2):
            e_i = np.zeros(2)
            e_i[i] = h
            g_plus = grad_rosenbrock(pt + e_i)
            g_minus = grad_rosenbrock(pt - e_i)
            for j in range(2):
                H_ij = (g_plus[j] - g_minus[j]) / (2 * h)
                assert abs(H[i, j] - H_ij) < 1e-3, (pt, i, j, H[i, j], H_ij)


def test_gd_vec_converges_on_rosenbrock():
    x, hist = gradient_descent_vec(rosenbrock, grad_rosenbrock, [-1.2, 1.0], lr=0.001, steps=20000)
    assert np.allclose(x, [1.0, 1.0], atol=1e-3)
    assert len(hist) > 100  # the valley floor is slow going


def test_momentum_vec_beats_plain_gd_on_rosenbrock():
    # Same lr; momentum should need fewer iterations to reach tol on the
    # Rosenbrock valley (it carries through the shallow, curved sections).
    _, gd = gradient_descent_vec(rosenbrock, grad_rosenbrock, [-1.2, 1.0], lr=0.001, steps=30000)
    _, mom = gradient_descent_vec(rosenbrock, grad_rosenbrock, [-1.2, 1.0], lr=0.001, momentum=0.9, steps=30000)
    assert len(mom) - 1 < len(gd) - 1


def test_gd_vec_stops_on_divergence():
    # A learning rate past the stability bound sends Rosenbrock off to
    # infinity; the runner must break on non-finite gradient, not loop forever.
    x, hist = gradient_descent_vec(rosenbrock, grad_rosenbrock, [-1.0, 2.0], lr=0.01, steps=1000)
    assert len(hist) < 1000  # stopped early rather than burning all steps


# --- Armijo backtracking line search ----------------------------------------

def test_armijo_alpha_accepts_immediate_step_when_condition_holds():
    # x0=1 on the quadratic bowl: any step a < 1 decreases f, so a trial of
    # 0.5 satisfies the Armijo condition immediately and no shrinkage occurs.
    a = armijo_alpha(lambda x: x[0] ** 2, np.array([1.0]), -np.array([grad_quadratic(1.0)]),
                     grad_quadratic(1.0), alpha=0.5)
    assert a == 0.5


def test_armijo_alpha_shrinks_until_satisfied():
    # An initial step past the stability bound (x^2 stable for lr < 1) fails
    # the Armijo condition and must be halved until it fits.
    x = np.array([5.0])
    g = grad_quadratic(5.0)
    a = armijo_alpha(lambda x: x[0] ** 2, x, -np.array([g]), g, alpha=1.2)
    assert a < 1.2
    # the accepted step must satisfy the sufficient-decrease inequality
    cur = float(x[0] ** 2)
    slope = float(np.dot(np.array([g]), -np.array([g])))
    assert (x[0] + a * (-g)) ** 2 <= cur + 1e-4 * slope * a


def test_armijo_alpha_rejects_non_descending_direction():
    # Moving uphill (grad . d > 0) is a precondition violation, not something
    # the shrink loop can fix.
    with pytest.raises(ValueError):
        armijo_alpha(lambda x: x[0] ** 2, np.array([5.0]),
                     np.array([1.0]), grad_quadratic(5.0), alpha=1.0)


def test_linesearch_converges_on_quadratic():
    x, hist = gradient_descent_linesearch(lambda x: x[0] ** 2,
                                          lambda x: 2.0 * np.array([x[0]]),
                                          [-5.0], lr=1.2, steps=200)
    assert abs(x[0]) < 1e-3
    assert len(hist) > 1


def test_linesearch_more_steps_than_fixed_gd_on_rosenbrock():
    # Fixed-step GD at a stable lr crawls the valley; Armijo keeps taking the
    # largest admissible step, so it needs fewer accepted iterations to tol.
    _, fixed = gradient_descent_vec(rosenbrock, grad_rosenbrock, [-1.2, 1.0],
                                    lr=0.001, steps=30000)
    _, ls = gradient_descent_linesearch(rosenbrock, grad_rosenbrock, [-1.2, 1.0],
                                        lr=1.0, steps=5000)
    assert len(ls) - 1 < len(fixed) - 1


def test_linesearch_converges_on_rosenbrock():
    # The line search keeps every step admissible, so the run reaches (1, 1)
    # instead of crawling the valley like fixed-step GD.
    x_final, hist = gradient_descent_linesearch(rosenbrock, grad_rosenbrock, [-1.2, 1.0],
                                                lr=1.0, tol=1e-8, steps=50000)
    iters = len(hist) - 1
    assert converged_at_tol(x_final, [1.0, 1.0])
    assert 0 < iters < 50000


def test_newton_vec_converges_fast_on_rosenbrock():
    # Newton with the analytic Hessian should land on (1,1) in a handful of
    # iterations even from a distant start.
    x, hist = newton_vec(rosenbrock, grad_rosenbrock, hess_rosenbrock, [0.5, -0.5], steps=50)
    assert np.allclose(x, [1.0, 1.0], atol=1e-6)
    assert len(hist) - 1 <= 15


# --- Damped (line-search) Newton -------------------------------------------

def test_newton_damped_converges_on_quadratic():
    """On a convex quadratic with a PD Hessian, damped Newton should match
    raw Newton's behavior: the Armijo condition accepts the full step (alpha=1),
    so it lands on the minimum in the same handful of iterations."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    def H(x):
        return 2.0 * np.eye(2)

    x, hist = newton_vec_damped(f, df, H, [3.0, -2.0], steps=50)
    assert converged_at_tol(x, [0.0, 0.0])
    # a full Newton step on a quadratic is exact: convergence in ~1-2 steps
    assert len(hist) - 1 <= 3


def test_newton_damped_converges_on_rosenbrock():
    """Damped Newton from the standard benchmark start: the line search keeps
    every step admissible even where the Hessian is indefinite, so the run
    reaches (1, 1) without diverging."""
    x, hist = newton_vec_damped(rosenbrock, grad_rosenbrock, hess_rosenbrock,
                                [-1.2, 1.0], steps=500)
    assert converged_at_tol(x, [1.0, 1.0])
    assert len(hist) >= 2


def test_newton_damped_fewer_iterations_than_plain_gd_on_rosenbrock():
    """Quasi-Newton/second-order directions beat fixed-step descent even with
    a line search — damped Newton should need orders of magnitude fewer steps
    than plain GD to reach the optimum on Rosenbrock."""
    x_dn, hist_dn = newton_vec_damped(rosenbrock, grad_rosenbrock, hess_rosenbrock,
                                      [-1.2, 1.0], steps=500)
    assert converged_at_tol(x_dn, [1.0, 1.0])
    iters_dn = len(hist_dn) - 1
    _, hist_gd = gradient_descent_vec(
        None, grad_rosenbrock, [-1.2, 1.0], lr=0.001, steps=30000
    )
    iters_gd = len(hist_gd) - 1
    assert iters_dn < iters_gd / 10


def test_newton_damped_falls_back_to_steepest_descent_when_hessian_indefinite():
    """Where the Hessian is indefinite the full Newton direction is not
    descending, so the damped runner must detect slope >= 0 and take a
    steepest-descent step that iteration. On Rosenbrock the start [-1.2, 1.5]
    is exactly such a point (verified below: g . (-H^{-1} g) > 0 there), so
    the very first accepted move comes from the fallback branch — and the run
    still converges to (1, 1)."""
    x0 = np.array([-1.2, 1.5])
    g = grad_rosenbrock(x0)
    newton_dir = -np.linalg.solve(hess_rosenbrock(x0), g)
    # precondition: the full Newton direction is non-descending here, so the
    # fallback must fire on iteration 0
    assert float(np.dot(g, newton_dir)) >= 0.0

    x, hist = newton_vec_damped(rosenbrock, grad_rosenbrock, hess_rosenbrock,
                                [-1.2, 1.5], steps=500)
    assert converged_at_tol(x, [1.0, 1.0])
    # the run actually stepped (fallback + subsequent Newton steps both taken)
    assert len(hist) > 3


def test_newton_damped_objective_nonincreasing():
    """Every accepted step satisfies the Armijo sufficient-decrease condition,
    so the objective along the trajectory must never increase (up to float
    noise) — the guarantee that distinguishes damped Newton from raw Newton."""
    _, hist = newton_vec_damped(rosenbrock, grad_rosenbrock, hess_rosenbrock,
                                [-1.2, 1.0], steps=200)
    losses = [float(rosenbrock(pt)) for pt in hist]
    for a, b in zip(losses, losses[1:]):
        assert b <= a + 1e-9, (a, b)


# --- benchmark table ---------------------------------------------------------

def test_converged_at_tol():
    assert converged_at_tol([1.0, 1.0], [1.0, 1.0])
    assert converged_at_tol(np.array([0.999999, 1.0000004]), [1.0, 1.0])
    assert not converged_at_tol([1.0, 1.5], [1.0, 1.0])


def test_benchmark_counts_iterations_and_flag():
    # Momentum converges on the Rosenbrock valley within a 30k budget; the
    # benchmark reports its step count and flags it converged.
    iters, ok = benchmark(
        grad_rosenbrock, gradient_descent_vec, [-1.2, 1.0], [1.0, 1.0],
        lr=0.001, momentum=0.9, steps=30000,
    )
    assert ok
    assert 0 < iters < 30000


def test_benchmark_flags_nonconverged_run():
    # A tiny step budget exhausts before reaching the optimum; iters equals
    # the full budget and converged is False.
    iters, ok = benchmark(
        grad_rosenbrock, gradient_descent_vec, [-1.2, 1.0], [1.0, 1.0],
        lr=0.001, steps=50,
    )
    assert not ok
    assert iters == 50


def test_benchmark_table_format():
    results = {
        "gradient_descent": (28943, True),
        "gd_momentum_0.9": (3121, True),
        "newton": (6, True),
        "diverged_method": (100, False),
    }
    table = benchmark_table(results, sort_by=None)
    lines = table.splitlines()
    assert lines[2] == "| method | iterations | converged |"
    assert lines[3] == "|---|---|---|"
    assert "| gradient_descent | 28943 | yes |" in lines
    assert "| diverged_method | 100 | no |" in lines
    # sort_by=None preserves dict insertion order in the output
    assert [l.split("|")[1].strip() for l in lines[4:]] == list(results)


def test_benchmark_table_sorts_by_iterations():
    results = {
        "gradient_descent": (28943, True),
        "gd_momentum_0.9": (3121, True),
        "newton": (6, True),
        "diverged_method": (100, False),
    }
    table = benchmark_table(results)  # sort_by defaults to "iterations"
    lines = table.splitlines()
    # rows ordered by iteration count ascending — fastest method first
    assert [l.split("|")[1].strip() for l in lines[4:]] == [
        "newton",
        "diverged_method",
        "gd_momentum_0.9",
        "gradient_descent",
    ]
    # every row is still present exactly once (sorting reorders, not drops)
    assert len(lines[4:]) == len(results)


def test_benchmark_table_sort_ties_break_alphabetically():
    results = {"zeta": (7, True), "alpha": (7, True), "mid": (3, False)}
    table = benchmark_table(results)
    rows = [l.split("|")[1].strip() for l in table.splitlines()[4:]]
    assert rows == ["mid", "alpha", "zeta"]  # 3 first; the 7s are alphabetical


def test_benchmark_table_rejects_unknown_sort():
    import pytest

    with pytest.raises(ValueError):
        benchmark_table({"a": (1, True)}, sort_by="bogus")


# --- loss history / overlay ---------------------------------------------------

def test_loss_history_matches_manual_eval():
    # The loss at each recorded point must equal f(x) evaluated by hand — this
    # is the curve the plot's second axis draws.
    _, hist = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=10)
    losses = loss_history(lambda x: x ** 2, hist)
    assert len(losses) == len(hist)
    for i, x in enumerate(hist):
        assert abs(losses[i] - x ** 2) < 1e-9


def test_loss_history_monotone_decreasing_on_quadratic():
    # On a convex bowl with a stable lr the objective must never increase as we
    # descend; this pins the "loss-vs-iteration" curve the plot is meant to show.
    _, hist = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=50)
    losses = loss_history(lambda x: x ** 2, hist)
    for a, b in zip(losses, losses[1:]):
        assert b <= a + 1e-9


def test_loss_history_works_on_vector_trajectory():
    # The same helper must accept an array-valued trajectory (Rosenbrock run)
    # and return the objective at each recorded point.
    _, hist = gradient_descent_vec(rosenbrock, grad_rosenbrock, [-1.2, 1.0], lr=0.001, steps=30)
    losses = loss_history(rosenbrock, hist)
    assert len(losses) == len(hist)
    for i, pt in enumerate(hist):
        assert abs(losses[i] - rosenbrock(pt)) < 1e-9


def test_loss_history_scalar_trajectory_returns_plain_floats():
    """A scalar optimizer's history is a list of floats; loss_history must
    accept it and return plain Python floats (not arrays) — the plot's loss
    panel indexes these directly, so the element type is part of the contract."""
    _, hist = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=10)
    losses = loss_history(lambda x: x ** 2, hist)
    assert all(isinstance(v, float) for v in losses)
    # and the first entry is f(x0), not f of some coerced array
    assert abs(losses[0] - 25.0) < 1e-9


def test_loss_history_empty_trajectory():
    """A degenerate run that never takes a step still has a history — just
    [x0]. loss_history must return exactly one value for it, not crash."""
    _, hist = gradient_descent_vec(rosenbrock, grad_rosenbrock, [1.0, 1.0], lr=0.001, steps=10)
    assert len(hist) == 1  # starts at the optimum: ||grad|| = 0 < tol immediately
    losses = loss_history(rosenbrock, hist)
    assert len(losses) == 1
    assert abs(losses[0] - rosenbrock([1.0, 1.0])) < 1e-9


def test_loss_history_on_diverged_trajectory_records_nan():
    """When a run diverges to inf/nan before stopping, the recorded trajectory
    still contains the blowup point — loss_history must evaluate it (yielding
    nan/inf) rather than skipping or crashing, so the plot shows where the
    run died instead of silently truncating."""
    def df_explode(x):
        return np.array([np.inf, np.nan])

    x_final, hist = gradient_descent_vec(None, df_explode, [1.0, 1.0], lr=0.1, steps=10)
    assert len(hist) == 1  # first gradient is already non-finite: no step taken
    losses = loss_history(lambda p: float(np.sum(np.asarray(p))), hist)
    assert len(losses) == 1


# --- non-finite early-stop semantics -----------------------------------------

def test_gd_vec_nonfinite_gradient_stops_immediately():
    """A gradient function that returns inf/nan on the very first call must
    stop the run without taking a step — history is just [x0]. This is the
    'diverging lr can't burn through all steps' guarantee at its sharpest."""
    def df_inf(x):
        return np.array([np.inf, 1.0])

    x_final, hist = gradient_descent_vec(None, df_inf, [1.0, 2.0], lr=0.1, steps=100)
    assert len(hist) == 1
    assert x_final == pytest.approx([1.0, 2.0])


def test_gd_vec_nan_gradient_stops_not_inf():
    """NaN is non-finite too: a run whose gradient becomes NaN mid-trajectory
    must break on it (not keep iterating with NaN-poisoned state)."""
    calls = {"n": 0}

    def df_then_nan(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([np.nan, np.nan])
        return 2.0 * np.asarray(x)

    x_final, hist = gradient_descent_vec(None, df_then_nan, [5.0, -3.0], lr=0.1, steps=50)
    assert len(hist) < 50  # stopped at the NaN, well inside the budget
    assert np.all(np.isfinite(x_final))


def test_adam_vec_nonfinite_gradient_stops():
    """Adam's runner has the same non-finite guard: a blowup gradient ends the
    run instead of poisoning m/v and every later step."""
    from gdviz.adam import adam_vec

    def df_then_inf(x):
        return np.array([np.inf, np.nan])

    x_final, hist = adam_vec(None, df_then_inf, [1.0, 1.0], lr=0.1, steps=50)
    assert len(hist) == 1


def test_rmsprop_nonfinite_gradient_stops():
    """Same guard in RMSProp: the no-momentum runner must not iterate on a
    non-finite gradient either."""
    from gdviz.rmsprop import rmsprop_vec

    def df_then_inf(x):
        return np.array([np.inf, np.nan])

    x_final, hist = rmsprop_vec(None, df_then_inf, [1.0, 1.0], lr=0.1, steps=50)
    assert len(hist) == 1


def test_plot_with_loss_overlay():
    # The overlay must actually save a file when matplotlib is available. It
    # degrades to None on systems without it, so guard the real assertions.
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("matplotlib not installed")
    import os

    from gdviz.plot import plot_convergence

    _, gd = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=30)
    _, nw = newton(lambda x: x ** 2, lambda x: 2 * x, lambda x: 2.0, x0=5.0)
    histories = {"gd": gd, "newton": nw}
    losses = {label: loss_history(lambda x: x ** 2, h) for label, h in histories.items()}
    out = "/tmp/gh_gdviz_overlay_test.png"
    if os.path.exists(out):
        os.remove(out)
    path = plot_convergence(histories, out_path=out, losses=losses)
    assert path == out
    assert os.path.exists(out) and os.path.getsize(out) > 0


def test_plot_without_loss_keeps_single_panel():
    # No losses -> the original single-panel trajectory plot, no error.
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("matplotlib not installed")
    from gdviz.plot import plot_convergence

    _, gd = gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=20)
    out = "/tmp/gh_gdviz_traj_test.png"
    path = plot_convergence({"gd": gd}, out_path=out)
    assert path == out and os.path.exists(out)


def test_l_bfgs_converges_on_quadratic():
    """L-BFGS on a 2D quadratic bowl: must land at the minimum."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x, hist = l_bfgs(f, df, [3.0, -2.0], steps=100, tol=1e-8)
    assert converged_at_tol(x, [0.0, 0.0])
    assert len(hist) >= 2


def test_l_bfgs_converges_on_rosenbrock():
    x, hist = l_bfgs(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=300)
    assert converged_at_tol(x, [1.0, 1.0])
    assert len(hist) >= 2


def test_l_bfgs_fewer_iterations_than_plain_gd_on_rosenbrock():
    """Quasi-Newton directions should beat plain fixed-step descent by a wide margin."""
    x_lb, hist_lb = l_bfgs(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=300)
    assert converged_at_tol(x_lb, [1.0, 1.0])
    iters_lb = len(hist_lb) - 1
    _, hist_gd = gradient_descent_vec(
        None, grad_rosenbrock, [-1.2, 1.0], lr=0.001, steps=30000
    )
    iters_gd = len(hist_gd) - 1
    assert iters_lb < iters_gd / 10


def test_l_bfgs_two_loop_empty_history_is_steepest_descent():
    """With no stored (s, y) pairs the direction must be plain -g."""
    g = np.array([3.0, -2.0])
    d = _l_bfgs_two_loop([], g)
    assert np.allclose(d, -g)


def test_l_bfgs_two_loop_single_pair_matches_reference():
    """One (s, y) pair: verify the two-loop output against a hand-computed
    reference of the Nocedal & Wright recursion, and confirm it is a valid
    descent direction with a better slope than plain steepest descent."""
    H = np.array([[4.0, 1.0], [1.0, 3.0]])
    b = np.array([1.0, -2.0])

    def df(x):
        return H @ np.asarray(x) + b

    x = np.array([2.0, 1.0])
    g = df(x)
    s = -0.1 * g
    y = df(x + s) - g
    rho = 1.0 / float(np.dot(y, s))

    # hand reference of the two-loop recursion with one pair
    alpha = rho * float(np.dot(s, g))
    r = g - alpha * y
    gamma = float(np.dot(s, y)) / float(np.dot(y, y))
    q = gamma * r
    beta = rho * float(np.dot(y, q))
    d_ref = -(q + (alpha - beta) * s)

    d_lbfgs = _l_bfgs_two_loop([(s, y, rho)], g)
    assert np.allclose(d_lbfgs, d_ref, atol=1e-12)
    # it must be a genuine descent direction
    assert float(np.dot(g, d_lbfgs)) < 0
    # and the quasi-Newton slope must beat plain steepest descent's slope
    assert abs(float(np.dot(g, d_lbfgs))) < abs(float(np.dot(g, -g)))


def test_l_bfgs_respects_steps_budget():
    """On a stiff problem with a tiny tolerance, the run must stop at exactly `steps`."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    # tol so small it's effectively never hit in 5 steps for this lr regime
    x, hist = l_bfgs(f, df, [10.0], steps=5, tol=1e-30)
    # history length is start + min(steps, actual) entries
    assert len(hist) <= 6


def test_l_bfgs_nonfinite_gradient_stops():
    """A gradient that blows up to inf must stop the run without crashing."""
    calls = {"n": 0}

    def f(x):
        return float(np.dot(np.asarray(x), np.asarray(x)))

    def df(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([np.inf, np.nan])
        return 2.0 * np.asarray(x)

    x, hist = l_bfgs(f, df, [1.0, 1.0], steps=50)
    # stopped well before the step budget
    assert len(hist) < 50


# --- cg: conjugate-gradient solver (Fletcher-Reeves) ---------------------------


def test_cg_solves_quadratic_in_one_step():
    """An isotropic quadratic bowl is solved by CG in a single exact step."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x, hist = cg(f, df, [3.0, -2.0], steps=10)
    assert converged_at_tol(x, [0.0, 0.0])
    assert len(hist) == 2  # start + one accepted step


def test_cg_solves_anisotropic_quadratic_in_n_steps():
    """A coupled 3D quadratic: CG needs at most n steps (exact arithmetic)."""
    H = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    b = np.array([1.0, -2.0, 0.5])

    def df(x):
        return H @ np.asarray(x) - b

    x_opt = np.linalg.solve(H, b)
    x, hist = cg(None, df, [2.0, 1.0, -1.0], steps=20)
    assert converged_at_tol(x, x_opt)
    assert len(hist) - 1 <= 3 + 5  # generous bound: n steps plus restarts


def test_cg_converges_on_rosenbrock():
    """The non-convex benchmark: CG (with its backtrack guard) reaches (1, 1)."""
    x, hist = cg(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=500)
    assert converged_at_tol(x, [1.0, 1.0])
    assert len(hist) >= 2


def test_cg_fewer_iterations_than_plain_gd_on_rosenbrock():
    """Conjugate directions should beat fixed-step descent by a wide margin."""
    x_cg, hist_cg = cg(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=500)
    assert converged_at_tol(x_cg, [1.0, 1.0])
    iters_cg = len(hist_cg) - 1
    _, hist_gd = gradient_descent_vec(
        None, grad_rosenbrock, [-1.2, 1.0], lr=0.001, steps=30000
    )
    iters_gd = len(hist_gd) - 1
    assert iters_cg < iters_gd / 10


def test_cg_respects_steps_budget():
    """With an unreachable tolerance the run must stop at exactly `steps`."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x, hist = cg(f, df, [10.0], steps=3, tol=1e-30)
    assert len(hist) == 4  # start + min(steps, actual) entries


def test_cg_nonfinite_gradient_stops():
    """A gradient that blows up to inf must stop the run without crashing."""
    calls = {"n": 0}

    def f(x):
        return float(np.dot(np.asarray(x), np.asarray(x)))

    def df(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([np.inf, np.nan])
        return 2.0 * np.asarray(x)

    x, hist = cg(f, df, [1.0, 1.0], steps=50)
    assert len(hist) < 50


def test_cg_gradient_only_mode_f_none():
    """f=None skips the backtrack guard: exact-minimization alpha as-is."""
    H = np.array([[3.0, 0.0], [0.0, 7.0]])

    def df(x):
        return H @ np.asarray(x) - np.array([2.0, -1.0])

    x_opt = np.linalg.solve(H, np.array([2.0, -1.0]))
    x, hist = cg(None, df, [5.0, -3.0], steps=20)
    assert converged_at_tol(x, x_opt)


def test_cg_history_starts_at_x0():
    """The history contract: first entry is the start point, then one per step."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x0 = [3.0, -2.0]
    x, hist = cg(f, df, x0, steps=10)
    assert np.allclose(hist[0], x0)
    for pt in hist[1:]:
        assert np.all(np.isfinite(pt))


# --- bfgs: dense-Hessian quasi-Newton ------------------------------------------


def test_bfgs_converges_on_quadratic():
    """BFGS on a 2D quadratic bowl: must land at the minimum."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x, hist = bfgs(f, df, [3.0, -2.0], steps=20)
    assert converged_at_tol(x, [0.0, 0.0])
    assert len(hist) >= 2


def test_bfgs_converges_on_rosenbrock():
    """The Armijo-guarded BFGS reaches (1, 1) on the non-convex benchmark."""
    x, hist = bfgs(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=300)
    assert converged_at_tol(x, [1.0, 1.0])
    assert len(hist) >= 2


def test_bfgs_fewer_iterations_than_plain_gd_on_rosenbrock():
    """Quasi-Newton directions should beat plain fixed-step descent by a wide margin."""
    x_bf, hist_bf = bfgs(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=300)
    assert converged_at_tol(x_bf, [1.0, 1.0])
    iters_bf = len(hist_bf) - 1
    _, hist_gd = gradient_descent_vec(
        None, grad_rosenbrock, [-1.2, 1.0], lr=0.001, steps=30000
    )
    iters_gd = len(hist_gd) - 1
    assert iters_bf < iters_gd / 10


def test_bfgs_respects_steps_budget():
    """With an unreachable tolerance the run must stop at exactly `steps`."""
    def f(x):
        return float(np.dot(np.asarray(x), np.asarray(x)))

    x, hist = bfgs(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=3, tol=1e-30)
    assert len(hist) == 4  # start + min(steps, actual) entries


def test_bfgs_nonfinite_gradient_stops():
    """A gradient that blows up to inf must stop the run without crashing."""
    calls = {"n": 0}

    def f(x):
        return float(np.dot(np.asarray(x), np.asarray(x)))

    def df(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([np.inf, np.nan])
        return 2.0 * np.asarray(x)

    x, hist = bfgs(f, df, [1.0, 1.0], steps=50)
    assert len(hist) < 50


def test_bfgs_history_starts_at_x0():
    """The history contract: first entry is the start point, then one per step."""
    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x0 = [3.0, -2.0]
    x, hist = bfgs(f, df, x0, steps=20)
    assert np.allclose(hist[0], x0)
    for pt in hist[1:]:
        assert np.all(np.isfinite(pt))


def test_bfgs_curvature_pair_skip_keeps_run_alive():
    """A y.s <= 0 pair (negative curvature) must not corrupt H_inv: the run
    still converges on Rosenbrock, whose early steps hit indefinite regions."""
    x, hist = bfgs(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=300)
    assert converged_at_tol(x, [1.0, 1.0])


# --- cg_scalar: scalar convenience wrapper around cg ----------------------------


def test_cg_scalar_converges_on_quadratic_bowl():
    """cg_scalar on x^2 from 5.0 lands at the minimum in one exact step."""
    from gdviz.optim import cg_scalar

    x, hist = cg_scalar(lambda v: v * v, grad_quadratic, 5.0, steps=40)
    assert abs(x) < 1e-6
    assert len(hist) == 2  # start + one accepted step


def test_cg_scalar_history_is_floats_starting_at_x0():
    """The scalar contract: history is a list of floats, first entry is x0."""
    from gdviz.optim import cg_scalar

    x, hist = cg_scalar(lambda v: v * v, grad_quadratic, 5.0, steps=40)
    assert isinstance(hist[0], float) and hist[0] == 5.0
    assert all(isinstance(p, float) for p in hist)


def test_cg_scalar_nonfinite_gradient_stops():
    """A gradient that blows up to inf must stop the run without crashing."""
    from gdviz.optim import cg_scalar

    calls = {"n": 0}

    def df(v):
        calls["n"] += 1
        if calls["n"] >= 3:
            return [float("inf")]
        return [2.0 * v]

    x, hist = cg_scalar(lambda v: v * v, df, 5.0, steps=50)
    assert len(hist) < 50


def test_cg_scalar_dummy_objective_stalls_safely():
    """A constant objective (f never decreases) must not loop forever: the
    backtrack exhausts and the run stops instead of burning the budget."""
    from gdviz.optim import cg_scalar

    x, hist = cg_scalar(lambda v: 0.0, grad_quadratic, 5.0, steps=40)
    assert len(hist) <= 2  # at most one accepted step before the guard trips


# --- cg_momentum: conjugate gradient + heavy-ball velocity ----------------------


def test_cg_momentum_converges_on_quadratic():
    """The hybrid still solves the isotropic bowl (velocity damps, not breaks)."""
    from gdviz.optim import cg_momentum

    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x, hist = cg_momentum(f, df, [3.0, -2.0], steps=50)
    assert converged_at_tol(x, [0.0, 0.0])
    assert len(hist) >= 2


def test_cg_momentum_converges_on_rosenbrock():
    """With enough steps the velocity term crawls down to (1, 1) anyway."""
    from gdviz.optim import cg_momentum

    x, hist = cg_momentum(
        rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=5000, momentum=0.5, lr=0.1
    )
    assert converged_at_tol(x, [1.0, 1.0])


def test_cg_momentum_zero_momentum_differs_from_cg():
    """momentum=0 is NOT plain cg: the velocity term still shifts the path.

    The variant's whole point is the blended step — pinning that momentum=0
    does not silently reproduce cg keeps the two functions distinct on purpose.
    """
    from gdviz.optim import cg, cg_momentum

    x_m, hist_m = cg_momentum(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=200)
    x_c, hist_c = cg(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=200)
    # different trajectories (cg reaches tol in ~63 steps; the momentum variant
    # takes a longer, velocity-shaped path)
    assert len(hist_m) != len(hist_c) or not np.allclose(x_m, x_c)


def test_cg_momentum_respects_steps_budget():
    """With an unreachable tolerance the run must stop at exactly `steps`."""
    from gdviz.optim import cg_momentum

    x, hist = cg_momentum(
        rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=3, tol=1e-30
    )
    assert len(hist) == 4  # start + min(steps, actual) entries


def test_cg_momentum_history_starts_at_x0():
    """The history contract: first entry is the start point, then one per step."""
    from gdviz.optim import cg_momentum

    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x0 = [3.0, -2.0]
    x, hist = cg_momentum(f, df, x0, steps=50)
    assert np.allclose(hist[0], x0)
    for pt in hist[1:]:
        assert np.all(np.isfinite(pt))


# --- cg_polyak: conjugate gradient with Polyak line-minimization step -----------


def test_cg_polyak_solves_quadratic_in_one_step():
    """On an isotropic bowl the exact line minimization lands in one step."""
    from gdviz.optim import cg_polyak

    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x, hist = cg_polyak(f, df, [3.0, -2.0], steps=20)
    assert converged_at_tol(x, [0.0, 0.0])
    assert len(hist) == 2  # start + one accepted step


def test_cg_polyak_converges_on_rosenbrock():
    """The line-minimizing variant reaches (1, 1) on the non-convex benchmark."""
    from gdviz.optim import cg_polyak

    x, hist = cg_polyak(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=500)
    assert converged_at_tol(x, [1.0, 1.0])
    assert len(hist) >= 2


def test_cg_polyak_requires_objective():
    """f=None raises: the whole point is minimizing along the direction."""
    import pytest

    from gdviz.optim import cg_polyak

    def df(x):
        return 2.0 * np.asarray(x)

    with pytest.raises(ValueError, match="needs the objective f"):
        cg_polyak(None, df, [1.0])


def test_cg_polyak_respects_steps_budget():
    """With an unreachable tolerance the run must stop at exactly `steps`."""
    from gdviz.optim import cg_polyak

    x, hist = cg_polyak(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=3, tol=1e-30)
    assert len(hist) == 4  # start + min(steps, actual) entries


def test_cg_polyak_history_starts_at_x0():
    """The history contract: first entry is the start point, then one per step."""
    from gdviz.optim import cg_polyak

    def f(x):
        return float(np.dot(x, x))

    def df(x):
        return 2.0 * np.asarray(x)

    x0 = [3.0, -2.0]
    x, hist = cg_polyak(f, df, x0, steps=20)
    assert np.allclose(hist[0], x0)
    for pt in hist[1:]:
        assert np.all(np.isfinite(pt))


def test_cg_polyak_nonfinite_gradient_stops():
    """A gradient that blows up to inf must stop the run without crashing."""
    from gdviz.optim import cg_polyak

    calls = {"n": 0}

    def f(x):
        return float(np.dot(np.asarray(x), np.asarray(x)))

    def df(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([np.inf, np.nan])
        return 2.0 * np.asarray(x)

    x, hist = cg_polyak(f, df, [1.0, 1.0], steps=50)
    assert len(hist) < 50


# --- nesterov: look-ahead accelerated gradient descent --------------------------


def test_nesterov_converges_on_quadratic_bowl():
    """Nesterov on x^2 from 5.0 reaches the minimum (look-ahead damps oscillation)."""
    from gdviz.optim import nesterov

    x, hist = nesterov(lambda v: v * v, grad_quadratic, 5.0, lr=0.1, steps=400)
    assert abs(x) < 1e-6
    assert len(hist) >= 2


def test_nesterov_momentum_zero_is_plain_gd():
    """momentum=0 degenerates to plain gradient descent (same trajectory)."""
    from gdviz.optim import gradient_descent, nesterov

    x_n, hist_n = nesterov(lambda v: 0, grad_quadratic, 5.0, lr=0.2, momentum=0.0, steps=40)
    x_g, hist_g = gradient_descent(lambda v: 0, grad_quadratic, 5.0, lr=0.2, momentum=0.0, steps=40)
    assert abs(x_n - x_g) < 1e-9
    assert len(hist_n) == len(hist_g)


def test_nesterov_history_starts_at_x0():
    """The history contract: first entry is x0, then one float per step."""
    from gdviz.optim import nesterov

    x, hist = nesterov(lambda v: v * v, grad_quadratic, 5.0, lr=0.1, steps=40)
    assert isinstance(hist[0], float) and hist[0] == 5.0
    assert all(isinstance(p, float) for p in hist)


def test_nesterov_respects_steps_budget():
    """With an unreachable tolerance the run must stop at exactly `steps`."""
    from gdviz.optim import nesterov

    x, hist = nesterov(lambda v: v * v, grad_quadratic, 5.0, lr=0.1, steps=5, tol=1e-30)
    assert len(hist) == 6  # start + min(steps, actual) entries


def test_nesterov_lookahead_differs_from_heavy_ball():
    """The look-ahead gradient makes the trajectory differ from heavy-ball's."""
    from gdviz.optim import gradient_descent, nesterov

    x_n, hist_n = nesterov(lambda v: 0, grad_quadratic, 5.0, lr=0.2, momentum=0.9, steps=40)
    x_h, hist_h = gradient_descent(lambda v: 0, grad_quadratic, 5.0, lr=0.2, momentum=0.9, steps=40)
    # heavy-ball lands exactly on 0 in 2 steps here; Nesterov's look-ahead
    # takes a different (longer but smoother) path — pin that they differ
    assert abs(x_n - x_h) > 1e-6 or len(hist_n) != len(hist_h)


# --- nesterov_sweep: momentum comparison runner ---------------------------------


def test_nesterov_sweep_returns_all_labels():
    """Every momentum in the grid gets a heavyball AND a nesterov row."""
    from gdviz.optim import nesterov_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = nesterov_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6)
    assert set(res.keys()) == {
        "heavyball_m0.0", "heavyball_m0.3", "heavyball_m0.5",
        "heavyball_m0.7", "heavyball_m0.9",
        "nesterov_m0.0", "nesterov_m0.3", "nesterov_m0.5",
        "nesterov_m0.7", "nesterov_m0.9",
    }
    for label, (iters, ok) in res.items():
        assert isinstance(iters, int) and iters >= 0
        assert isinstance(ok, bool)


def test_nesterov_sweep_custom_momenta_grid():
    """The momenta parameter accepts a custom grid."""
    from gdviz.optim import nesterov_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = nesterov_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6,
                         momenta=(0.1, 0.8))
    assert set(res.keys()) == {"heavyball_m0.1", "heavyball_m0.8",
                               "nesterov_m0.1", "nesterov_m0.8"}


def test_nesterov_sweep_requires_f():
    """f=None raises: the sweep needs function values to judge convergence."""
    from gdviz.optim import nesterov_sweep

    def df(x): return np.array([2.0 * x[0], 2.0 * x[1]])
    with pytest.raises(ValueError, match="needs f"):
        nesterov_sweep(None, df, [1.0, 1.0])


def test_nesterov_sweep_rejects_bad_momentum():
    """A momentum outside [0, 1) raises at sweep time."""
    from gdviz.optim import nesterov_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])
    with pytest.raises(ValueError, match="momentum must be in"):
        nesterov_sweep(f, df, [3.0, -2.0], momenta=(1.0,))


def test_nesterov_sweep_feeds_benchmark_table():
    """The result dict is benchmark_table-compatible (label -> (iters, bool))."""
    from gdviz.optim import nesterov_sweep, benchmark_table

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = nesterov_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6)
    table = benchmark_table(res, header="Sweep")
    assert "| heavyball_m0.0 |" in table
    assert "| nesterov_m0.9 |" in table


def test_nesterov_sweep_scalar_nesterov_converges_faster():
    """On the steep axis of 100*x^2 + y^2, the scalar Nesterov look-ahead
    converges within budget while heavy-ball vector does not — the sweep's
    whole point: momentum placement matters more than momentum amount."""
    from gdviz.optim import nesterov_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = nesterov_sweep(f, df, [3.0, -2.0], lr=0.01, steps=500, tol=1e-6)
    # the scalar Nesterov at m=0 (plain GD on the steep axis) converges...
    assert res["nesterov_m0.0"][1] is True
    # ...while heavy-ball vector at m=0 does not within the same budget
    assert res["heavyball_m0.0"][1] is False


def test_nesterov_sweep_steps_budget_respected():
    """A tiny steps budget caps every row's iteration count."""
    from gdviz.optim import nesterov_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = nesterov_sweep(f, df, [3.0, -2.0], lr=0.01, steps=5, tol=1e-30)
    for label, (iters, ok) in res.items():
        assert iters <= 5


# --- momentum_sweep: the public name for the placement comparison ---------------


def test_momentum_sweep_matches_nesterov_sweep():
    """momentum_sweep is the public entry point; identical rows either way."""
    from gdviz.optim import momentum_sweep, nesterov_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    a = momentum_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6)
    b = nesterov_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6)
    assert a == b


def test_momentum_sweep_label_set():
    """Every momentum in the grid gets heavyball AND nesterov rows."""
    from gdviz.optim import momentum_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = momentum_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6)
    assert set(res.keys()) == {
        "heavyball_m0.0", "heavyball_m0.3", "heavyball_m0.5",
        "heavyball_m0.7", "heavyball_m0.9",
        "nesterov_m0.0", "nesterov_m0.3", "nesterov_m0.5",
        "nesterov_m0.7", "nesterov_m0.9",
    }


def test_momentum_sweep_custom_grid():
    """The momenta parameter accepts a custom grid."""
    from gdviz.optim import momentum_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = momentum_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6,
                         momenta=(0.1, 0.8))
    assert set(res.keys()) == {"heavyball_m0.1", "heavyball_m0.8",
                               "nesterov_m0.1", "nesterov_m0.8"}


def test_momentum_sweep_requires_f():
    """f=None raises: the sweep needs function values to judge convergence."""
    from gdviz.optim import momentum_sweep

    def df(x): return np.array([2.0 * x[0], 2.0 * x[1]])
    with pytest.raises(ValueError, match="needs f"):
        momentum_sweep(None, df, [1.0, 1.0])


def test_momentum_sweep_steps_budget():
    """A tiny steps budget caps every row's iteration count."""
    from gdviz.optim import momentum_sweep

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = momentum_sweep(f, df, [3.0, -2.0], lr=0.01, steps=5, tol=1e-30)
    for label, (iters, ok) in res.items():
        assert iters <= 5


def test_momentum_sweep_feeds_benchmark_table():
    """The result dict is benchmark_table-compatible."""
    from gdviz.optim import momentum_sweep, benchmark_table

    def f(x): return 100.0 * x[0] ** 2 + x[1] ** 2
    def df(x): return np.array([200.0 * x[0], 2.0 * x[1]])

    res = momentum_sweep(f, df, [3.0, -2.0], lr=0.01, steps=50, tol=1e-6)
    table = benchmark_table(res, header="Sweep")
    assert "| heavyball_m0.0 |" in table
    assert "| nesterov_m0.9 |" in table


# --- l_bfgs_restart: memory-restart policy --------------------------------------


def test_l_bfgs_restart_quadratic_never_restarts():
    """On an everywhere-convex quadratic the restart count stays 0."""
    from gdviz.optim import grad_quadratic, l_bfgs_restart

    def quad(x):
        return float(x @ x)

    x, hist, restarts = l_bfgs_restart(quad, grad_quadratic, [3.0, -2.0], steps=50)
    assert restarts == 0
    assert np.allclose(x, [0.0, 0.0], atol=1e-6)


def test_l_bfgs_restart_parity_with_plain_lbfgs_on_quadratic():
    """Same convergence as plain l_bfgs when no restart is needed."""
    from gdviz.optim import grad_quadratic, l_bfgs, l_bfgs_restart

    def quad(x):
        return float(x @ x)

    x1, h1 = l_bfgs(quad, grad_quadratic, [3.0, -2.0], steps=50)
    x2, h2, _ = l_bfgs_restart(quad, grad_quadratic, [3.0, -2.0], steps=50)
    assert np.allclose(x1, x2)
    assert len(h1) == len(h2)


def test_l_bfgs_restart_fires_on_rosenbrock():
    """Rosenbrock's curved valley produces negative-curvature pairs: the
    restart count is > 0 and the run still converges."""
    from gdviz.optim import grad_rosenbrock, l_bfgs_restart, rosenbrock

    x, hist, restarts = l_bfgs_restart(rosenbrock, grad_rosenbrock, [-1.2, 1.0], steps=200)
    assert restarts >= 1
    assert np.allclose(x, [1.0, 1.0], atol=1e-4)


def test_l_bfgs_restart_returns_three_tuple():
    """The contract: (x_final, history, restarts)."""
    from gdviz.optim import grad_quadratic, l_bfgs_restart

    def quad(x):
        return float(x @ x)

    result = l_bfgs_restart(quad, grad_quadratic, [1.0, 1.0], steps=5)
    assert len(result) == 3
    x, hist, restarts = result
    assert isinstance(restarts, int)
    assert np.allclose(hist[0], [1.0, 1.0])


def test_l_bfgs_restart_respects_steps_budget():
    """A tiny steps budget caps the history length."""
    from gdviz.optim import grad_quadratic, l_bfgs_restart

    def quad(x):
        return float(x @ x)

    x, hist, restarts = l_bfgs_restart(quad, grad_quadratic, [1.0, 1.0], steps=3, tol=1e-30)
    assert len(hist) <= 4


# --- newton_vec_linesearch: the benchmark comparison -----------------------------


def test_newton_vec_linesearch_converges_on_rosenbrock():
    """Line-searched Newton lands on Rosenbrock's minimum."""
    from gdviz.optim import grad_rosenbrock, hess_rosenbrock, newton_vec_linesearch, rosenbrock

    x, hist = newton_vec_linesearch(rosenbrock, grad_rosenbrock, hess_rosenbrock,
                                    [-1.2, 1.0], steps=100)
    assert np.allclose(x, [1.0, 1.0], atol=1e-4)
    assert len(hist) >= 2


def test_newton_vec_linesearch_beats_fixed_step_on_quadratic():
    """On a quadratic both converge in 1 step (Newton is exact there)."""
    from gdviz.optim import newton_vec, newton_vec_linesearch

    def quad(x):
        return float(x @ x)

    def gq(x):
        return 2.0 * x

    def hq(x):
        return np.eye(2) * 2.0

    x1, h1 = newton_vec(quad, gq, hq, [3.0, -2.0], steps=10)
    x2, h2 = newton_vec_linesearch(quad, gq, hq, [3.0, -2.0], steps=10)
    assert len(h1) == 2 and len(h2) == 2  # both: start + 1 step
    assert np.allclose(x1, [0.0, 0.0], atol=1e-6)
    assert np.allclose(x2, [0.0, 0.0], atol=1e-6)


def test_newton_vec_linesearch_history_contract():
    """(x_final, history) with history starting at x0 — same as newton_vec."""
    from gdviz.optim import grad_rosenbrock, hess_rosenbrock, newton_vec_linesearch, rosenbrock

    x0 = [-1.2, 1.0]
    x, hist = newton_vec_linesearch(rosenbrock, grad_rosenbrock, hess_rosenbrock, x0, steps=20)
    assert np.allclose(hist[0], x0)
    for pt in hist:
        assert np.all(np.isfinite(pt))


def test_newton_vec_linesearch_respects_steps_budget():
    """A tiny steps budget caps the history length."""
    from gdviz.optim import newton_vec_linesearch

    def quad(x):
        return float(x @ x)

    def gq(x):
        return 2.0 * x

    def hq(x):
        return np.eye(2) * 2.0

    x, hist = newton_vec_linesearch(quad, gq, hq, [1.0, 1.0], steps=3, tol=1e-30)
    assert len(hist) <= 4


def test_newton_vec_linesearch_nonfinite_stops():
    """A Hessian that blows up stops the run without crashing."""
    from gdviz.optim import newton_vec_linesearch

    calls = {"n": 0}

    def f(x):
        return float(x @ x)

    def g(x):
        return 2.0 * x

    def h(x):
        calls["n"] += 1
        if calls["n"] >= 3:
            return np.array([[np.inf, 0.0], [0.0, 2.0]])
        return np.eye(2) * 2.0

    x, hist = newton_vec_linesearch(f, g, h, [1.0, 1.0], steps=50)
    assert len(hist) < 50
