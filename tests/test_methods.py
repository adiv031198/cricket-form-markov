"""Unit tests of the from-scratch methods against exact answers and NumPy.
Run:  python -m pytest tests      (or  python tests/test_methods.py)"""
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from methods import (my_absorption_times, my_count_transitions, my_fundamental_matrix, my_gauss_solve,  # noqa: E402
                     my_markov_test_statistic, my_matrix_power, my_row_normalize, my_steady_state)
from simulate import P_TRUE, simulate_chain  # noqa: E402

RNG = np.random.default_rng(0)


def test_rows_sum_to_one():
    n = RNG.integers(1, 50, size=(4, 5))
    assert np.allclose(my_row_normalize(n).sum(axis=1), 1)


def test_hand_example_exact():
    x = ["FSB".index(c) for c in "FSBBFSSBFFBSBBF"]
    P = my_row_normalize(my_count_transitions(x, 3), exact=True)
    assert list(my_steady_state(P)) == [Fr(2, 7), Fr(2, 7), Fr(3, 7)]


def test_absorbing_example_exact():
    Q = np.array([[Fr(1, 2), Fr(1, 4)], [Fr(1, 4), Fr(2, 3)]], dtype=object)
    assert list(my_absorption_times(my_fundamental_matrix(Q))) == [Fr(28, 5), Fr(36, 5)]


def test_matrix_power_matches_numpy():
    P = my_row_normalize(RNG.integers(1, 9, size=(5, 5)))
    for n in (1, 2, 7, 20):
        assert np.abs(my_matrix_power(P, n) - np.linalg.matrix_power(P, n)).max() < 1e-12


def test_gauss_solve_matches_numpy():
    for _ in range(20):
        A = RNG.normal(size=(6, 6)) + 6 * np.eye(6)
        b = RNG.normal(size=6)
        assert np.abs(my_gauss_solve(A, b) - np.linalg.solve(A, b)).max() < 1e-10


def test_gauss_solve_rejects_singular():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])
    try:
        my_gauss_solve(A, np.ones(2))
    except ValueError:
        return
    raise AssertionError("a singular matrix should raise ValueError")


def test_markov_test_quiet_on_markov_chain():
    x = simulate_chain(P_TRUE, T=20_000, seed=0)
    x2, df = my_markov_test_statistic(x, 3)
    assert x2 < df + 4 * np.sqrt(2 * df)         # far below what dependence would give


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("pass", t.__name__)
    print(f"{len(tests)} tests passed")
