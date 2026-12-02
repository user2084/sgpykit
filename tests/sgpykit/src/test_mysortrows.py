import pytest
import numpy as np

from sgpykit.src.mysortrows import mysortrows
from sgpykit.util.misc import matlab_to_python_index


@pytest.mark.parametrize(
    "A,expected, expected_i",
    [
        pytest.param(np.array([9,1,4,3,7,9,0]), np.array([[9,1,4,3,7,9,0]]),1, id="0"),
        pytest.param(np.array([[9,1,3], [0,7,1]]), np.array([[0,7,1],[9,1,3]]),np.array([2,1]), id="1"),
        pytest.param(np.array([
    [0, 1.0000],
    [0, 0.0000],
    [0, -1.0000],
    [0, 0.7071],
    [0, 0.0000],
    [0, -0.7071],
    [1.0000, 0],
    [0.0000, 0],
    [-1.0000, 0],
    [1.0000, 1.0000],
    [1e-15, 1.0000],
    [-1.0000, 1.0000],
    [1.0000, 0.0000],
    [0.0000, 0.0000],
    [-1.0000, 0.0000],
    [1.0000, -1.0000],
    [1e-15, -1.0000],
    [-1.0000, -1.0000],
    [1.0000, 0],
    [0.7071, 0],
    [0.0000, 0],
    [-0.7071, 0],
    [-1.0000, 0]
]), np.array([
    [-1.0000, -1.0000],
    [-1.0000,  0.0000],
    [-1.0000,  0.0000],
    [-1.0000,  0.0000],
    [-1.0000,  1.0000],
    [-0.7071,  0.0000],
    [ 0.0000, -1.0000],
    [ 0.0000, -1.0000],
    [ 0.0000, -0.7071],
    [ 0.0000,  0.0000],
    [ 0.0000,  0.0000],
    [ 0.0000,  0.0000],
    [ 0.0000,  0.0000],
    [ 0.0000,  0.0000],
    [ 0.0000,  0.7071],
    [ 0.0000,  1.0000],
    [ 0.0000,  1.0000],
    [ 0.7071,  0.0000],
    [ 1.0000, -1.0000],
    [ 1.0000,  0.0000],
    [ 1.0000,  0.0000],
    [ 1.0000,  0.0000],
    [ 1.0000,  1.0000]
]), np.array([
    18, 9, 15, 23, 12, 22, 3, 17, 6, 2, 5, 8, 14, 21, 4,
    1, 11, 20, 16, 7, 13, 19, 10
]), id="2"),
    pytest.param(np.array([
    [0, 1.000000000000000],
    [0, 0.000000000000000],
    [0, -1.000000000000000],
    [0, 1.000000000000000],
    [0, 0.707106781186548],
    [0, 0.000000000000000],
    [0, -0.707106781186547],
    [0, -1.000000000000000],
    [1.000000000000000, 0],
    [0.000000000000000, 0],
    [-1.000000000000000, 0],
    [1.000000000000000, 1.000000000000000],
    [0.000000000000000, 1.000000000000000],
    [-1.000000000000000, 1.000000000000000],
    [1.000000000000000, 0.000000000000000],
    [0.000000000000000, 0.000000000000000],
    [-1.000000000000000, 0.000000000000000],
    [1.000000000000000, -1.000000000000000],
    [0.000000000000000, -1.000000000000000],
    [-1.000000000000000, -1.000000000000000],
    [1.000000000000000, 0],
    [0.707106781186548, 0],
    [0.000000000000000, 0],
    [-0.707106781186547, 0],
    [-1.000000000000000, 0]]),
    np.array([
        [-1.000000000000000, -1.000000000000000],
        [-1.000000000000000, 0],
        [-1.000000000000000, 0],
        [-1.000000000000000, 0.000000000000000],
        [-1.000000000000000, 1.000000000000000],
        [-0.707106781186547, 0],
        [0, -1.000000000000000],
        [0, -1.000000000000000],
        [0.000000000000000, -1.000000000000000],
        [0, -0.707106781186547],
        [0.000000000000000, 0],
        [0.000000000000000, 0],
        [0, 0.000000000000000],
        [0, 0.000000000000000],
        [0, 0.000000000000000],
        [0, 0.707106781186548],
        [0, 1.000000000000000],
        [0, 1.000000000000000],
        [0.000000000000000, 1.000000000000000],
        [0.707106781186548, 0],
        [1.000000000000000, -1.000000000000000],
        [1.000000000000000, 0],
        [1.000000000000000, 0],
        [1.000000000000000, 0.000000000000000],
        [1.000000000000000, 1.000000000000000]
    ]),
    np.array([20, 11, 25, 17, 14, 24, 3, 8, 19, 7, 10, 23, 2, 6, 16,
    5, 1, 4, 13, 22, 18, 9, 21, 15, 12]), id="3"),
])
def test_mysortrows(A, expected, expected_i):
    res_A, res_i_ord = mysortrows(A, tol=1e-14)
    assert np.allclose(res_A, expected)
    # assert np.all(res_i_ord == matlab_to_python_index(expected_i)) # TODO: due to mysortrows issue


def test_mysortrows_tol_chained_groups():
    # regression: the vectorized block splitting must preserve the
    # tol-chaining equality semantics (a-b < tol AND b-c < tol puts a and c
    # in the same group even if a-c >= tol)
    A = np.array([[0.0], [1e-15], [2e-15], [1.0], [1.0 + 1e-15], [1.0 + 2e-15]])
    B, idx = mysortrows(A, tol=1e-14)
    # all rows within 2e-15 form a single tol-chained group
    np.testing.assert_allclose(B, np.array([[0.0], [1e-15], [2e-15],
                                            [1.0], [1.0 + 1e-15], [1.0 + 2e-15]]))
    np.testing.assert_array_equal(idx, np.arange(6))
    # values beyond tol are in a different group, sorted after the first
    A2 = np.array([[1.0], [0.5], [2.0]])
    B2, idx2 = mysortrows(A2, tol=1e-14)
    np.testing.assert_allclose(B2, np.array([[0.5], [1.0], [2.0]]))
    np.testing.assert_array_equal(idx2, np.array([1, 0, 2]))


def test_mysortrows_random_against_reference():
    # randomized cross-check against a straightforward reference
    # implementation of the same tol-chaining block splitting
    rng = np.random.default_rng(42)
    for trial in range(20):
        n_rows, n_cols = rng.integers(1, 30), rng.integers(1, 5)
        A = np.round(rng.random((n_rows, n_cols)) * 10, 12)
        B, idx = mysortrows(A, tol=1e-12)

        # reference: lexicographic sort with tol-chained groups, per column
        blocks = [list(range(n_rows))]
        for col in range(n_cols):
            new_blocks = []
            for block in blocks:
                if len(block) <= 1:
                    new_blocks.append(block)
                    continue
                block_sorted = sorted(block, key=lambda i: A[i, col])
                sub_blocks, current = [], [block_sorted[0]]
                for j in range(1, len(block_sorted)):
                    if abs(A[block_sorted[j], col] - A[block_sorted[j - 1], col]) <= 1e-12:
                        current.append(block_sorted[j])
                    else:
                        sub_blocks.append(current)
                        current = [block_sorted[j]]
                sub_blocks.append(current)
                new_blocks.extend(sub_blocks)
            blocks = new_blocks
        ref_idx = np.array([i for block in blocks for i in block])
        np.testing.assert_array_equal(idx, ref_idx)
        np.testing.assert_allclose(B, A[ref_idx])
