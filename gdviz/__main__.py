"""Demo: minimize x^2 from x0=5 with GD, momentum-GD, Adam, RMSProp and Newton; then run all methods on the 2D Rosenbrock benchmark and print a markdown convergence table (method, iterations to tol, converged?)."""
import argparse
import json

from .adam import adam_vec
from .rmsprop import rmsprop_vec
from .optim import (
    cg,
    gradient_descent,
    gradient_descent_linesearch,
    newton,
    grad_quadratic,
    benchmark,
    benchmark_table,
    converged_at_tol,
    convergence_report,
    gradient_descent_vec,
    newton_vec,
    newton_vec_damped,
    rosenbrock,
    grad_rosenbrock,
    hess_rosenbrock,
    l_bfgs,
    loss_history,
)


OPTIMIZERS = {
    "gd": lambda: gradient_descent(lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, steps=40),
    "gd_momentum_0.9": lambda: gradient_descent(
        lambda x: 0, grad_quadratic, x0=5.0, lr=0.2, momentum=0.9, steps=40
    ),
    "adam": lambda: adam_vec(
        lambda x: float(x[0] ** 2), lambda x: [2.0 * x[0]], [5.0], lr=0.1, steps=400
    ),
    # RMSProp on the scalar bowl: the raw-gradient step is ~lr per iteration
    # (normalized by the constant-gradient RMS), so it needs ~50x more steps
    # than Adam's momentum-corrected variant to grind 5.0 down to tol.
    "rmsprop": lambda: rmsprop_vec(
        lambda x: float(x[0] ** 2), lambda x: [2.0 * x[0]], [5.0], lr=0.1, steps=4000
    ),
    "newton": lambda: newton(lambda x: x**2, lambda x: 2 * x, lambda x: 2.0, x0=5.0),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--optimizer",
        action="append",
        choices=sorted(OPTIMIZERS),
        dest="optimizers",
        default=None,
        help=(
            "method(s) to run on the scalar x^2 bowl (repeatable); "
            f"choices: {', '.join(sorted(OPTIMIZERS))}; default: all"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "machine-readable output: replace the pretty-printed JSON report "
            "with the benchmark results as a single JSON object (per-method "
            "iteration counts + convergence, plus converged/fastest_converged "
            "summaries); the markdown table and convergence plot are skipped"
        ),
    )
    parser.add_argument(
        "--sort",
        choices=["iterations", "none"],
        default="iterations",
        help=(
            "order for the markdown benchmark table: 'iterations' sorts rows "
            "by iteration count ascending (fastest first, ties alphabetical — "
            "the default); 'none' preserves method insertion order"
        ),
    )
    args = parser.parse_args(argv)

    if args.optimizers is None:
        selected = list(OPTIMIZERS)
    elif len(args.optimizers) != len(set(args.optimizers)):
        dupes = sorted({o for o in args.optimizers if args.optimizers.count(o) > 1})
        parser.error(f"--optimizer given more than once: {', '.join(dupes)}")
    else:
        selected = args.optimizers

    runs = {name: OPTIMIZERS[name]() for name in selected}
    report = {"quadratic_bowl": {}}
    for name in selected:
        x_final, hist = runs[name]
        x_val = float(x_final[0]) if hasattr(x_final, "__len__") else float(x_final)
        report["quadratic_bowl"][name] = {
            "final_x": round(x_val, 6),
            "iterations": len(hist) - 1,
        }

    # Rosenbrock 2D benchmark: minimum at (1, 1). Plain descent crawls the
    # curved valley floor and needs tens of thousands of steps; momentum cuts
    # it to thousands. Newton (Hessian solve) lands in five.
    x0 = [-1.2, 1.0]
    # benchmark() passes the objective through as None (the vector optimizers
    # only need the gradient), but the line-search variant evaluates f for its
    # Armijo test — so it gets rosenbrock explicitly.
    bench_results = {
        "gradient_descent": benchmark(grad_rosenbrock, gradient_descent_vec, x0, [1.0, 1.0], lr=0.001, steps=30000),
        "gd_momentum_0.9": benchmark(
            grad_rosenbrock, gradient_descent_vec, x0, [1.0, 1.0], lr=0.001, momentum=0.9, steps=30000
        ),
    }
    # Adam: bias-corrected per-coordinate adaptation. No line search — the
    # adaptive step size is the whole point — so it sits between momentum-GD
    # and L-BFGS on this benchmark: faster than raw descent, still far from
    # quasi-Newton territory.
    bench_results["adam"] = benchmark(grad_rosenbrock, adam_vec, x0, [1.0, 1.0], lr=0.02, steps=30000)
    # RMSProp: same per-coordinate RMS normalization as Adam's second moment,
    # but no momentum term — the step is the raw gradient divided by the RMS
    # estimate. On the stretched bowl that stalls into a limit cycle; on
    # Rosenbrock it burns the budget without reaching tol (the table says 'no',
    # which is the honest result and the point of the contrast row).
    bench_results["rmsprop"] = benchmark(grad_rosenbrock, rmsprop_vec, x0, [1.0, 1.0], lr=0.1, steps=30000)
    ls_x, ls_hist = gradient_descent_linesearch(rosenbrock, grad_rosenbrock, x0, lr=1.0, steps=5000)
    bench_results["gd_armijo_linesearch"] = (
        len(ls_hist) - 1,
        converged_at_tol(ls_x, [1.0, 1.0]),
    )
    # L-BFGS takes (f, df) like the other vector optimizers — but benchmark()
    # passes the gradient as its first arg, so call it directly here, the same
    # way Newton is handled below. Two-loop recursion + Armijo line search;
    # should land near Newton's iteration count using only gradients.
    lb_x, lb_hist = l_bfgs(rosenbrock, grad_rosenbrock, x0, steps=300)
    bench_results["l_bfgs"] = (len(lb_hist) - 1, converged_at_tol(lb_x, [1.0, 1.0]))
    # Conjugate gradient (Fletcher-Reeves): gradient-only like L-BFGS but with
    # conjugate directions and an overshoot backtrack instead of a full line
    # search — should land between momentum-GD and L-BFGS on this benchmark.
    cg_x, cg_hist = cg(rosenbrock, grad_rosenbrock, x0, steps=300)
    bench_results["cg_fletcher_reeves"] = (len(cg_hist) - 1, converged_at_tol(cg_x, [1.0, 1.0]))
    # Damped (line-search) Newton: same Hessian solves, but the step is
    # shrunk until it satisfies Armijo — so it converges from starts where
    # raw Newton's full step overshoots into the non-convex region.
    dn_x, dn_hist = newton_vec_damped(rosenbrock, grad_rosenbrock, hess_rosenbrock, x0, steps=200)
    bench_results["newton_damped"] = (len(dn_hist) - 1, converged_at_tol(dn_x, [1.0, 1.0]))
    # Newton needs a Hessian as a separate arg, so call it directly
    nw_v, nw_hist_v = newton_vec(rosenbrock, grad_rosenbrock, hess_rosenbrock, [0.5, -0.5], steps=50)
    bench_results["newton"] = (len(nw_hist_v) - 1, converged_at_tol(nw_v, [1.0, 1.0]))
    report["rosenbrock_2d"] = {
        label: {"iterations": iters, "converged": ok}
        for label, (iters, ok) in bench_results.items()
    }
    if args.json:
        # --json: one machine-readable document for the whole run — the
        # benchmark table's rows plus its derived summaries. The markdown
        # table and convergence plot are skipped so stdout stays parseable.
        print(convergence_report(bench_results))
        return

    print(json.dumps(report, indent=2))
    print()
    print(benchmark_table(bench_results, sort_by=None if args.sort == "none" else "iterations"))

    # Convergence plot: trajectory on top, objective (log scale) below. The
    # loss panel is the real signal — x-trajectories look similar for methods
    # that actually differ in how fast the objective drops.
    from .plot import plot_convergence
    trajectories = {name: hist for name, (_, hist) in runs.items()}
    losses = {label: loss_history(lambda x: x ** 2, hist) for label, hist in trajectories.items()}
    print(plot_convergence(trajectories, out_path="convergence.png", losses=losses))


if __name__ == "__main__":
    main()
