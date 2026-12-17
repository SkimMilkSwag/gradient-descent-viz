"""Tests for the demo CLI's --json flag and the convergence_report helper.

The default ``python -m gdviz`` run already prints a JSON report, so --json's
contract is about the *benchmark* output: a single machine-readable document
(the per-method iteration counts + convergence from the markdown table, plus
derived converged / fastest_converged summaries) in place of the table and
plot, so stdout is exactly one parseable object.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from gdviz.optim import (  # noqa: E402
    benchmark,
    convergence_report,
    gradient_descent_vec,
    grad_rosenbrock,
    rosenbrock,
)


def test_convergence_report_payload_shape():
    results = {
        "b": (10, True),
        "a": (20, True),
        "c": (500, False),
    }
    doc = json.loads(convergence_report(results))
    assert set(doc) == {"methods", "converged", "fastest_converged"}
    # per-method rows mirror the benchmark table's columns
    assert doc["methods"] == {
        "b": {"iterations": 10, "converged": True},
        "a": {"iterations": 20, "converged": True},
        "c": {"iterations": 500, "converged": False},
    }
    # derived summaries: sorted convergence list + fewest-iteration winner
    assert doc["converged"] == ["a", "b"]
    assert doc["fastest_converged"] == "b"


def test_convergence_report_no_converged_runs():
    doc = json.loads(convergence_report({"slow": (30000, False)}))
    assert doc["converged"] == []
    assert doc["fastest_converged"] is None
    assert doc["methods"]["slow"] == {"iterations": 30000, "converged": False}


def test_convergence_report_tie_breaks_alphabetically():
    doc = json.loads(
        convergence_report({"zeta": (7, True), "alpha": (7, True)})
    )
    assert doc["fastest_converged"] == "alpha"


def test_convergence_report_empty_results():
    """A zero-method run still yields a valid document (all-empty summaries)."""
    doc = json.loads(convergence_report({}))
    assert doc == {
        "methods": {},
        "converged": [],
        "fastest_converged": None,
    }


def test_convergence_report_fastest_ignores_lower_iters_that_didnt_converge():
    """Fewer iterations only wins among runs that actually reached tol."""
    doc = json.loads(
        convergence_report({
            "fast_stall": (3, False),   # cheap but never got there
            "slow_winner": (900, True),
            "mid": (500, True),
        })
    )
    assert doc["fastest_converged"] == "mid"
    assert doc["converged"] == ["mid", "slow_winner"]


def test_convergence_report_matches_benchmark_helper_output():
    """The helper consumes exactly what benchmark() produces per method."""
    x0 = [-1.2, 1.0]
    results = {
        "gd": benchmark(grad_rosenbrock, gradient_descent_vec, x0,
                        [1.0, 1.0], lr=0.001, steps=300),
    }
    doc = json.loads(convergence_report(results))
    iters, ok = results["gd"]
    assert doc["methods"]["gd"] == {"iterations": iters, "converged": ok}


def test_cli_json_flag_emits_single_document(tmp_path, monkeypatch, capsys):
    """--json: stdout is one JSON object; table and plot are skipped."""
    from gdviz import __main__ as demo

    monkeypatch.chdir(tmp_path)
    demo.main(["--json"])
    out = capsys.readouterr().out
    doc = json.loads(out)  # the whole stdout must be one parseable object

    assert set(doc) == {"methods", "converged", "fastest_converged"}
    # every method from the default benchmark run is present
    assert set(doc["methods"]) == {
        "gradient_descent", "gd_momentum_0.9", "adam", "rmsprop",
        "gd_armijo_linesearch", "l_bfgs", "cg_fletcher_reeves",
        "newton_damped", "newton",
    }
    # the table's honest rows carry over: rmsprop stalls, newton wins
    assert doc["methods"]["rmsprop"]["converged"] is False
    assert doc["fastest_converged"] == "newton"
    assert doc["converged"] == sorted(
        label for label, m in doc["methods"].items() if m["converged"]
    )
    # markdown table and plot lines are not mixed into the JSON stream
    assert "| method |" not in out
    assert "convergence.png" not in out


def test_cli_json_flag_combined_with_optimizer_selection(
    tmp_path, monkeypatch, capsys
):
    """--json and --optimizer compose: the bowl selection doesn't leak in."""
    from gdviz import __main__ as demo

    monkeypatch.chdir(tmp_path)
    rc = demo.main(["--optimizer", "newton", "--json"])
    out = capsys.readouterr().out
    doc = json.loads(out)
    # still the full benchmark document, not a bowl report
    assert "methods" in doc and "fastest_converged" in doc
    assert doc["methods"]["l_bfgs"]["converged"] is True
