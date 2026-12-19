# gradient-descent-viz

A from-scratch implementation of **gradient descent** and **Newton's method**
on simple convex problems, with iteration-by-iteration convergence tracking and
optional matplotlib plots. Written to make the *mechanics* of optimization
concrete: watch how many iterations each method needs, see the trajectories, and
understand why second-order methods converge faster on smooth bowls.

## Install

```bash
pip install -e .            # core (numpy only)
pip install -e .[plot]      # + matplotlib for convergence plots
```

## Run

```bash
python -m gdviz
# {
#   "quadratic_bowl": {
#     "gd":             {"final_x": 0.0, "iterations": 40},
#     "gd_momentum_0.9":{"final_x": 0.0, "iterations": 2},
#     "adam":           {"final_x": 0.0, "iterations": 358},
#     "rmsprop":        {"final_x": 0.0, "iterations": 94},
#     "newton":         {"final_x": 0.0, "iterations": 1}
#   },
#   "rosenbrock_2d": {
#     "gradient_descent":   {"iterations": 30000, "converged": true},
#     "gd_momentum_0.9":    {"iterations": 3020, "converged": true},
#     "adam":               {"iterations": 3930, "converged": true},
#     "rmsprop":            {"iterations": 30000, "converged": false},
#     "gd_armijo_linesearch": {"iterations": 5000, "converged": false},
#     "l_bfgs":             {"iterations": 63, "converged": true},
#     "cg_fletcher_reeves": {"iterations": 63, "converged": true},
#     "newton":             {"iterations": 5, "converged": true}
#   }
# }
#
# Benchmark (tol=1e-6)
#
# | method               | iterations | converged |
# |---|---|---|
# | gradient_descent     | 30000      | yes       |
# | gd_momentum_0.9      | 3020       | yes       |
# | adam                 | 3930       | yes       |
# | rmsprop              | 30000      | no        |
# | gd_armijo_linesearch | 5000       | no        |
# | l_bfgs               | 63         | yes       |
# | cg_fletcher_reeves   | 63         | yes       |
# | newton_damped        | 21         | yes       |
# | newton               | 5          | yes       |
```

Generate a convergence plot:

```bash
python -m gdviz.plot
# -> convergence.png
```

### Choosing which methods to run on the scalar bowl

The demo's quadratic-bowl section accepts `--optimizer` (repeatable) to restrict
which methods it runs — useful when iterating on one optimizer or printing a
smaller report. The Rosenbrock benchmark table always shows every method:

```bash
python -m gdviz --optimizer newton                  # one method
python -m gdviz --optimizer adam --optimizer rmsprop # several
# choices: adam, gd, gd_momentum_0.9, newton, rmsprop
```

Without the flag the demo runs all five, as before. Passing the same
`--optimizer` twice is an error (it would double-count the run), and an
unrecognized choice falls out of argparse's `choices` list with a usage message.

### Machine-readable output (`--json`)

By default the demo prints a pretty-printed JSON report, a markdown benchmark
table, and writes `convergence.png`. With `--json` the run instead prints a
single JSON object covering the whole benchmark — one parseable document on
stdout, nothing else:

```bash
python -m gdviz --json | python3 -c "import json,sys; print(json.load(sys.stdin)['fastest_converged'])"
# -> newton
```

The document carries per-method `iterations` / `converged` rows (the same
numbers as the markdown table), plus two derived summaries: `converged` (the
methods that reached tol, sorted) and `fastest_converged` (the converged method
with the fewest iterations — `null` when no run converges). The markdown table
and plot are skipped so stdout stays clean for piping into CI, dashboards, or
a diff. The report is produced by `gdviz.optim.convergence_report`, which takes
the same `{label: (iters, converged)}` mapping `benchmark()` returns and is the
library-level entry point if you're running the benchmark yourself.

### Ordering the benchmark table (`--sort`)

The markdown benchmark table is a leaderboard, so by default its rows are
sorted by iteration count ascending — fastest method first, ties broken
alphabetically by name. `--sort none` restores the raw insertion order (the
order the methods were run) when you want to read the table in that
sequence instead:

```bash
python -m gdviz                 # default: --sort iterations (fastest first)
python -m gdviz --sort none     # preserve method insertion order
```

`--sort` only reorders the markdown rows; `--json` output is unaffected (its
`methods` object keeps mapping order, and `converged` / `fastest_converged`
are derived independently). The same ordering lives at the library level as
the `sort_by` argument to `gdviz.optim.benchmark_table` (`"iterations"` or
`None`).

## What's here
- `gdviz/optim.py` — scalar `gradient_descent` (with optional momentum/velocity), `newton`, plus polynomial bowl helpers; vector `gradient_descent_vec` / `newton_vec`; an **Armijo backtracking line search** (`armijo_alpha`) and a line-search descent runner (`gradient_descent_linesearch`); **L-BFGS** from scratch (two-loop recursion + Armijo line search, `l_bfgs`); **L-BFGS with a restart policy** (`l_bfgs_restart`) — same runner plus an explicit memory reset when a curvature pair `y·s` goes non-positive (the standard rule for non-convex objectives like Rosenbrock: stale pairs from the curved valley poison later directions). Returns `(x, history, restarts)` so the restart count is testable: 0 on quadratics (everywhere convex), ≥1 on Rosenbrock from `[-1.2, 1.0]` where it fires ~20 times while still converging in 81 iterations; **BFGS** — the dense full-memory quasi-Newton sibling of L-BFGS (`bfgs`): an explicit inverse-Hessian approximation updated every iteration, O(d²) memory per step, included as the comparison point that shows what limited memory saves; **conjugate gradient** (Fletcher-Reeves, `cg`) — gradient-only like L-BFGS but with conjugate directions and an overshoot backtrack instead of a full line search; on an n-dimensional quadratic it solves in at most n steps, and on Rosenbrock it lands near L-BFGS's iteration count (63 vs 63 from `[-1.2, 1.0]`); **damped Newton** with an Armijo step size (`newton_vec_damped`, steepest-descent fallback when the Hessian is indefinite at the current point); **Newton line-search comparison** (`newton_vec_linesearch`) — the same Newton direction as `newton_vec` but each step accepted through `armijo_alpha`, so a test can pin "line-searched Newton never overshoots the curved valley" as one assertion (on Rosenbrock from `[-1.2, 1.0]`: fixed-step converges in 6 iterations, line-searched in 21 — the line search trades speed for robustness, and on quadratics both are exact in 1 step); the 2D **Rosenbrock** benchmark (`rosenbrock`, `grad_rosenbrock`, `hess_rosenbrock`); and a `benchmark` runner + `benchmark_table` (optionally sorted by iteration count) for printing method-vs-iteration-count markdown tables, plus `convergence_report` (the JSON twin of that table — per-method rows + converged / fastest-converged summaries). Also **`momentum_sweep`** (alias `nesterov_sweep`) — a momentum placement comparison runner: runs Nesterov look-ahead (scalar, on the steep axis) and heavy-ball (vector) across a grid of momenta from the same start point and returns benchmark-table-ready rows (`heavyball_m0.7`, `nesterov_m0.3`, ...). On the stretched 100*x²+y² bowl the sweep shows the placement effect: the scalar look-ahead converges within budget at m=0 where heavy-ball vector does not — momentum *placement* matters more than momentum amount
- `gdviz/adam.py` — **Adam** (Kingma & Ba 2015): bias-corrected first/second moment estimates with per-coordinate adaptive steps (`adam_vec`, scalar wrapper `adam`). No line search — the adaptive step size is the point; it's the workhorse of deep learning and a useful contrast to both fixed-step descent and quasi-Newton methods. The hyperparameters also travel as one object: `adam_config(lr=..., beta1=..., beta2=..., eps=...)` builds a config dict (defaults in `ADAM_DEFAULTS`, validated up front), and `adam_vec(..., cfg=cfg)` / `adam(..., cfg=cfg)` accept it — explicit keywords still win over the dict, so a one-off sweep never mutates a shared config
- `gdviz/adagrad.py` — **AdaGrad** (Duchi et al. 2011): per-coordinate steps divided by the root of the *accumulated* squared gradients (`adagrad_vec`, scalar wrapper `adagrad`). The first adaptive method in the repo and the predecessor of RMSProp/Adam: where RMSProp keeps a decaying EMA, AdaGrad's sum never forgets, so the effective learning rate decays toward zero over a long run — the tests pin that stall against `rmsprop_vec` on identical budgets (RMSProp converges in ~69 steps on the stretched bowl; AdaGrad needs thousands). Same config-dict contract as Adam: `adagrad_config(lr=..., eps=...)` with `ADAGRAD_DEFAULTS`, accepted by both runners via `cfg=`
- `gdviz/adamax.py` — **Adamax** (Kingma & Ba 2015, the paper's alternative head): same momentum + bias correction as Adam, but the denominator is the exponentially weighted *maximum* absolute gradient (`u = max(beta2*u, |g|)`) instead of an EMA of squares. The max is immune to a single huge gradient inflating the average — the stability argument for sparse/noisy objectives; a test pins that an outlier spike doesn't blow the step up. Same config-dict contract as Adam: `adamax_config(lr=..., beta1=..., beta2=..., eps=...)` with `ADAMAX_DEFAULTS`, accepted by both runners via `cfg=`
- `gdviz/rmsprop.py` — **RMSProp**: per-coordinate steps normalized by the root of an EMA of squared gradients, with *no* momentum term and no bias correction (`rmsprop_vec`, scalar wrapper `rmsprop`). The deliberate contrast to Adam: where Adam divides a bias-corrected momentum estimate by a bias-corrected RMS, RMSProp divides the raw gradient by an uncorrected RMS. On the stretched 100*x²+y² bowl that means the same global lr survives the scale mismatch without diverging (where fixed-step GD blows up), but without momentum to damp it the run settles into a flat limit cycle on the steep axis instead of converging — the tests pin that gap against `adam_vec` on identical budgets. Its hyperparameters also travel as one object: `rmsprop_config(lr=..., decay=..., eps=...)` builds a validated config dict (defaults in `RMSPROP_DEFAULTS`), and `rmsprop_vec(..., cfg=cfg)` / `rmsprop(..., cfg=cfg)` accept it — same contract as Adam's config variant
- `gdviz/plot.py` — optional convergence plotting (gracefully skipped without matplotlib)
- `gdviz/softmax.py` — **Softmax regression** (`softmax_gd`): full-batch gradient descent on multinomial logistic loss for multi-class problems — the repo's first *matrix*-weight optimizer (W is n_classes × n_features, plus a bias). The gradient is the classic softmax-regression residual form `mean((P - onehot(y))^T X)`; the history records `(loss, grad_norm)` per iteration so convergence and the contract are both testable. Includes a numerically stabilized `softmax()` (max-subtraction before exp) — huge logits don't overflow. On separable 3-class blobs it reaches train accuracy 1.0 from a zeros start
- `gdviz/logistic.py` — **Logistic regression** (`logistic_gd`): the binary twin of softmax_gd — full-batch GD on sigmoid cross-entropy for 2-class problems, with a numerically stabilized `sigmoid()` (branch-split so neither overflow nor underflow NaNs; at the extremes float64 rounds to exactly 0.0/1.0, which the tests pin as the stability contract). The gradient is the logistic-residual form `mean((p - y) x^T)`; history records `(loss, grad_norm)` per iteration. On separable blobs it reaches train accuracy 1.0 and the learned boundary separates the blob centres — the bridge between the repo's 1-D bowls and its matrix-weight softmax runner
- `gdviz/kmeans.py` — **K-means** (`kmeans`): Lloyd's algorithm from scratch with k-means++ seeding (`kmeans_plus_plus_init`, distance-weighted probability, seeded RNG for reproducibility). The repo's first *unsupervised* runner — no labels, no loss to descend, just assign → recompute → repeat until assignments stabilise. Empty clusters re-seed to the farthest point (standard repair); history records `(inertia, n_changed)` per iteration so convergence and the contract are both testable. On three well-separated blobs it recovers each blob as one cluster with centroids at the blob means
- `gdviz/agglomerative.py` — **Hierarchical agglomerative clustering** (`agglomerative`): bottom-up merges with single/complete/average linkage from scratch — the unsupervised sibling of k-means. Starts with every point as its own cluster and repeatedly merges the two closest clusters until `n_clusters` remain (or one, with `n_clusters=None`). The merge sequence IS the dendrogram: each merge records `(i, j, distance)` so a test can pin the merge order and a plot can draw the tree. Single linkage chains through dense bridges (the classic behaviour its mode is known for); complete/average give compact clusters. On two well-separated blobs all three linkages recover them exactly
- `gdviz/dbscan.py` — **DBSCAN-style density clustering** (`dbscan`): core/border/noise classification from scratch — the unsupervised runner that handles arbitrary-shape clusters and outliers. A point is *core* when ≥ `min_samples` points lie within `eps`; clusters grow by density-reachability from core points, borders join their cluster, unreachable points are noise (label -1). Returns `(labels, roles)` with the textbook core/border/noise classification so a test can pin it directly. No k needed, no centroid init — only eps and min_samples
- `gdviz/meanshift.py` — **Mean-shift clustering** (`meanshift`): flat-kernel density ascent to modes from scratch — the unsupervised runner with *no k at all*. Every point slides uphill on a kernel density estimate (one line of math: move to the neighbourhood centroid) until it reaches a local mode; points are then grouped by converged mode. The cluster count emerges from the data and the bandwidth — which is both the appeal and the trap: tiny bandwidth makes every point its own mode, huge bandwidth collapses everything into one. Returns `(modes, labels, history)` with per-iteration `(max_shift, n_moved)` so convergence and the contract are both testable. Tests pin mode recovery on well-separated blobs, the degenerate ends of the bandwidth trade-off, and the guards.
- `gdviz/spectral.py` — **Spectral clustering** (`spectral`): affinity-graph Laplacian eigenvector embedding + k-means on the embedding from scratch — the unsupervised runner that handles non-convex geometry (two moons, ring-around-center, bridge-connected blobs) that k-means' straight-line distances cut through. RBF affinity with the median-heuristic bandwidth (overridable via `gamma`), gamma-knife sparsification (Ng-Jordan-Weiss recipe), normalized-Laplacian eigenvectors as embedding coordinates, row-normalized k-means on top. Returns `(labels, embedding)` — the embedding is returned so tests can pin its contract directly; labels are ordered by first appearance (stable numbering). Raises ValueError on empty input or more clusters than samples. Tests pin blob recovery, bridge-blob purity, the embedding contract, degenerate-input guards, and the gamma override.
- `gdviz/pca.py` — **PCA** (`pca`): eigendecomposition of the covariance matrix for dimensionality reduction from scratch — the repo's first linear-algebra runner (no loss, no labels; just the spectral decomposition saying which directions carry variance). Centers the data, eigendecomposes the covariance, returns `components` (principal axes, descending eigenvalue order), `explained_variance` + `explained_variance_ratio` (the scree-plot numbers — each axis's share of total variance), the `projection` (centered-data coordinates in the principal basis), and the subtracted `mean` (so a projection reconstructs via `Z @ components.T + mean`). Raises ValueError on empty input or more components than features. Tests pin PC1 alignment with the blob-joining axis, variance ordering, ratio sums, round-trip reconstruction, and the guards.
- `gdviz/tsne.py` — **t-SNE-style neighbor embedding** (`tsne`): probabilistic neighborhood embedding with gradient descent on the KL objective from scratch — the unsupervised runner that answers "how do the groups LOOK in 2D". Per-row Gaussian affinities with perplexity-matched bandwidths (bisection search), symmetrized P, t-kernel Q (heavy tails), and the standard `4 * sum_j (p_ij - q_ij) * num_ij * (y_i - y_j)` gradient. Returns `(embedding, kl_history)` — the KL trajectory makes convergence testable. Raises ValueError on empty input or perplexity >= n/3. Tests pin cluster separation on well-separated blobs (between-blob centroid distance > within-blob spread), the KL-history contract, finiteness, seed reproducibility, and the guards.
- `gdviz/umap.py` — **UMAP-style neighbor embedding** (`umap`): fuzzy simplicial-set membership + all-pairs negative-sampling descent from scratch — the seventh unsupervised runner, trading t-SNE's exact KL objective for fuzzy topology. Each point's k nearest neighbours get a linearly-decaying membership (the fuzzy edge weight), symmetrized and row-normalized into P; the embedding is descended with an attractive/repulsive force pair `(P_ij - Q_ij) * num_ij * (y_i - y_j)` — membership-weighted pull toward fuzzy members against a bounded-mass Q push from every pair (the negative-sampling stand-in; real UMAP's O(n log n) trick samples negatives instead). Returns `(embedding, loss_history)` — the force-magnitude trajectory makes convergence testable. Raises ValueError on empty input or n_neighbors >= n_samples. Tests pin cluster separation on well-separated blobs (across several seeds), the loss-history contract, finiteness, seed reproducibility, and the guards.

## Notes

Momentum (velocity SGD) damps the oscillation plain descent shows on steep bowls and
cuts iteration count — but second-order info still wins. Newton's method uses the
second derivative and typically converges in 2–4 steps on these problems, versus
dozens for plain gradient descent — a good concrete demo of why second-order
information is expensive but powerful.

The Rosenbrock function is the non-convex stress test: its narrow curved valley
makes plain gradient descent crawl (30k+ iterations to the default tolerance from
`[-1.2, 1.0]`), momentum cuts that to ~4k, and Newton with the analytic Hessian
lands on `(1, 1)` in five. The vector runners stop early when a diverging
trajectory produces a non-finite gradient, so a bad learning rate can't burn
through all `steps`.

Conjugate gradient (`cg`) sits between momentum-GD and L-BFGS on this benchmark:
gradient-only like L-BFGS, but its directions are conjugate with respect to the
Hessian instead of built from stored (step, gradient-difference) pairs — so an
n-dimensional quadratic is solved in at most n steps with no line search at all.
On non-quadratic bowls it guards against overshoot by backtracking alpha until
the objective decreases and restarting from steepest descent when conjugacy goes
stale; pass `f=None` for gradient-only callers that want the raw
exact-minimization step. A scalar convenience wrapper, `cg_scalar`, delegates
to `cg` on 1-D problems with the same float-history contract as the other
scalar optimizers (`adam`, `rmsprop`). `cg_momentum` blends a heavy-ball
velocity term (`v = momentum*v - lr*g`) into each conjugate step: it keeps
converging on Rosenbrock but takes a longer, velocity-shaped path (~1.7k steps
vs cg's 63 from `[-1.2, 1.0]`) — the honest trade of stability for speed that
the momentum-GD row already demonstrates one method over. `cg_polyak` swaps
the closed-form alpha for an exact line minimization (bracket + golden-section
search along the conjugate direction): same n-step quadratic solve, but it
never overshoots on non-convex terrain — at the cost of extra objective probes
per iteration, and it requires `f` (passing `None` raises). `nesterov` is the
look-ahead heavy-ball: it evaluates the gradient at the point momentum would
carry us (`grad(x + momentum*v)`), which buys the optimal O(1/k²) rate on
smooth convex problems where plain heavy-ball only gets O(1/k).

Adam's hyperparameters also have a config-dict spelling for sweeps and shared
configs:

```python
from gdviz.adam import adam_config, adam_vec

cfg = adam_config(lr=0.05, beta2=0.99)   # partial overrides; rest default
x_final, hist = adam_vec(f, df, x0, steps=1000, cfg=cfg)
```

`adam_config()` validates the decay rates (must be in [0, 1)) and eps up front,
so a bad sweep fails at config time instead of mid-run. Explicit keywords still
beat the dict (`adam_vec(f, df, x0, lr=0.3, cfg=cfg)` uses 0.3), which keeps a
one-off experiment from mutating a shared config object.

RMSProp's hyperparameters have the same spelling:

```python
from gdviz.rmsprop import rmsprop_config, rmsprop_vec

cfg = rmsprop_config(lr=0.05, decay=0.95)   # partial overrides; rest default
x_final, hist = rmsprop_vec(f, df, x0, steps=1000, cfg=cfg)
```

`rmsprop_config()` validates `decay` (must be in [0, 1)) and eps the same way.
Unknown keys are ignored, partial dicts skip validation, and explicit keywords
still win over the dict — identical contract to Adam's config variant.

The Armijo line search is the other antidote to hand-tuned learning rates:
instead of a fixed step it takes the largest trial step (shrunk geometrically)
that satisfies the sufficient-decrease condition. On Rosenbrock it still needs
tens of thousands of steps — the valley floor is genuinely flat — but every step
is admissible, so it never diverges regardless of the initial trial length.

L-BFGS sits between first- and second-order: it approximates the inverse
Hessian from recent gradient differences (two-loop recursion, O(m*d) memory,
no Hessian evaluations) and pairs each quasi-Newton direction with an Armijo
line search. On Rosenbrock from `[-1.2, 1.0]` it lands on `(1, 1)` in ~60
iterations — thousands of times fewer than plain descent, using only gradient
information, at the cost of a line search per step.

Adam (`gdviz/adam.py`) is the adaptive-first-order contrast: bias-corrected
exponential moving averages of the gradient and its square rescale each
coordinate's step individually, so one global learning rate survives scale
mismatches that would make fixed-step GD diverge or crawl. No line search —
the adaptation *is* the stability mechanism. On Rosenbrock it beats momentum
descent but stays an order of magnitude behind L-BFGS: adaptive steps handle
the valley's curvature better than a constant step, but without a quasi-Newton
direction they still march along the floor.

RMSProp (`gdviz/rmsprop.py`) is Adam with the first moment removed: the same
per-coordinate RMS normalization, applied to the raw gradient instead of a
bias-corrected momentum estimate, and without bias correction on the second
moment. Two consequences show up in the demo numbers. On the scalar x² bowl it
finishes *faster* than Adam (94 vs 358 iterations to tol) — with a constant-
scale gradient the normalized step is ~lr per iteration regardless of distance,
so it grinds straight through. On the stretched anisotropic bowl, though, the
missing momentum means nothing damps the oscillation on the steep axis: the run
settles into a flat limit cycle whose objective stays put for thousands of
iterations, while Adam's momentum carries it across to the actual minimum. On
Rosenbrock the same no-momentum stall burns the full 30k-step budget without
reaching tol — the honest `no` row in the benchmark table is the whole point
of running it next to Adam.

Damped (line-search) Newton is the other end of the same tradeoff: it uses
the exact Hessian like Newton, but shrinks each Newton step with the Armijo
test until the sufficient-decrease condition holds (`newton_vec_damped`). The
result is a run that never diverges on non-convex regions where raw Newton's
full step overshoots — on Rosenbrock it converges from `[-1.2, 1.0]` in ~20
iterations, roughly 3x faster than L-BFGS while paying for one Hessian solve
per step instead of a line search.

## Tests

```bash
python -m pytest tests/ -v
```

## Plotting

Two plot modules, both optional (skipped gracefully without matplotlib):

- `gdviz/plot.py` — convergence *curves*: the x-trajectory plus an objective-vs-iteration panel (`plot_convergence`).
- `gdviz/contour.py` — the objective itself as a **2D filled contour** with each optimizer's recorded trajectory overlaid (`contour_plot`). On Rosenbrock this makes the iteration gap between crawling fixed-step descent and line-search / L-BFGS runs visible at a glance: one method leaves thousands of evenly spaced dots tracing the valley floor, the other reaches the minimum in a handful. Run it directly for a ready-made comparison plot:

```bash
python -m gdviz.contour
# -> rosenbrock_contour.png (fixed-step GD vs GD+Armijo line search vs L-BFGS on the Rosenbrock surface)
```

Non-finite surface values are masked before plotting so blowup outside the interesting region doesn't stretch the color scale, and 1-D (scalar-problem) trajectories are skipped when overlaying a 2D surface.

## License

MIT — see [LICENSE](LICENSE).
