"""Unit tests for the scoring and routing functions in 05_analysis.py.

Run from the repository root with either
    python -m pytest tests
or, without pytest,
    python tests/test_analysis.py
Only numpy and pandas are needed; no model outputs are read.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                       # so that `common` can be imported
_spec = importlib.util.spec_from_file_location("analysis", ROOT / "05_analysis.py")
analysis = importlib.util.module_from_spec(_spec)   # the file name starts with a digit,
_spec.loader.exec_module(analysis)                  # so it cannot be imported normally

# Hand-worked example: 2 models, 3 skills, kappa = 5.
#   skill 0: 4 validation questions; model A answers 3 correctly, model B 1
#   skill 1: 1 validation question;  model A answers it correctly, model B does not
#   skill 2: no validation question (unseen skill)
# Global validation accuracy: A = 0.8, B = 0.2.
N = np.array([4.0, 1.0, 0.0])
C = np.array([[3.0, 1.0, 0.0],
              [1.0, 0.0, 0.0]])
A = np.array([0.8, 0.2])
KAPPA = 5.0


def test_original_score():
    # correct - incorrect: A = 3-1, 1-0; B = 1-3, 0-1
    expected = [[2, 1, 0], [-2, -1, 0]]
    np.testing.assert_allclose(analysis.score_table("original", N, C, A, KAPPA), expected)


def test_normalized_score():
    # 2 * accuracy - 1: A = 2*(3/4)-1, 2*(1/1)-1; B = 2*(1/4)-1, 2*(0/1)-1
    got = analysis.score_table("normalized", N, C, A, KAPPA)
    np.testing.assert_allclose(got[:, :2], [[0.5, 1.0], [-0.5, -1.0]])


def test_beta_binomial_score():
    # 2 * (c + kappa*a) / (n + kappa) - 1
    #   A, skill 0: 2 * (3 + 4) / 9 - 1 = 5/9      A, skill 1: 2 * (1 + 4) / 6 - 1 = 2/3
    #   B, skill 0: 2 * (1 + 1) / 9 - 1 = -5/9     B, skill 1: 2 * (0 + 1) / 6 - 1 = -2/3
    got = analysis.score_table("beta_binomial", N, C, A, KAPPA)
    np.testing.assert_allclose(got[:, :2], [[5 / 9, 2 / 3], [-5 / 9, -2 / 3]])


def test_unseen_skill_fallback():
    # Skill 2 has no validation question. `original` contributes 0; the other two
    # fall back to the global accuracy on the [-1, 1] scale: 2*0.8-1 and 2*0.2-1.
    np.testing.assert_allclose(analysis.score_table("original", N, C, A, KAPPA)[:, 2], [0, 0])
    for method in ("normalized", "beta_binomial"):
        got = analysis.score_table(method, N, C, A, KAPPA)[:, 2]
        np.testing.assert_allclose(got, [0.6, -0.6], err_msg=method)


def test_route_is_deterministic():
    rng = np.random.default_rng(0)
    score = rng.normal(size=(6, 20))                        # 6 models, 20 skills
    g = rng.random(6)
    g = g / g.sum()
    Tq = rng.integers(0, 2, size=(50, 20)).astype(float)    # 50 test questions
    first = analysis.route(score, g, Tq, 3)
    second = analysis.route(score, g, Tq, 3)
    assert first.shape == (50, 3)
    np.testing.assert_array_equal(first, second)
    assert all(len(set(row)) == 3 for row in first)         # 3 different experts per question


def test_route_tie_breaking():
    # All scores are 0, so every model has the same local score and the weight is g.
    # Model 1 has the largest g; models 0 and 2 tie and model order decides (0 first).
    score = np.zeros((3, 2))
    g = np.array([0.25, 0.5, 0.25])
    Tq = np.ones((4, 2))
    np.testing.assert_array_equal(analysis.route(score, g, Tq, 2), np.tile([1, 0], (4, 1)))


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print(f"ok  {f.__name__}")
    print(f"{len(tests)} tests passed")
