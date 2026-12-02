import pytest
import numpy as np

from sgpykit import create_sparse_grid, reduce_sparse_grid, evaluate_on_sparse_grid, \
    recycle_from_points, knots_uniform, lev2knots_lin, ParallelContext
from sgpykit.main.evaluate_on_sparse_grid import (
    EvaluationResult,
    PreviousPoints,
    make_evaluation_result,
    make_previous_points,
)


@pytest.mark.parametrize(
    "N, w1, w2",
    [
        pytest.param(2,3,4, id="1"),
        pytest.param(4,1,2, id="2"),
    ]
)
def test_evaluate_on_sparse_grid(N, w1, w2):
    f = lambda x: sum(x)
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    evals_non_rec = evaluate_on_sparse_grid(f, T).evals
    res = evaluate_on_sparse_grid(f, S)
    res2 = evaluate_on_sparse_grid(f, T, previous=res)
    np.testing.assert_allclose(evals_non_rec, res2.evals, atol=1e-15)


@pytest.mark.parametrize(
    "N, w1, w2",
    [
        pytest.param(2,3,4, id="1"),
        pytest.param(4,1,2, id="2"),
    ]
)
def test_evaluate_on_sparse_grid_from_vector(N, w1, w2):
    f = lambda x: 2*x
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    evals_non_rec = evaluate_on_sparse_grid(f, T).evals
    res = evaluate_on_sparse_grid(f, S)
    res2 = evaluate_on_sparse_grid(f, T, previous=res)
    # multi-output functions are preserved through recycling
    assert res2.evals.shape[0] == res.evals.shape[0]
    np.testing.assert_allclose(evals_non_rec, res2.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_reduced_grid_input():
    # passing a reduced grid directly is allowed and yields a fully
    # recyclable token (with grid=None, so a later recycling call uses the
    # coordinate-based comparison)
    f = lambda x: sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_non_rec = evaluate_on_sparse_grid(f, Tr).evals
    res = evaluate_on_sparse_grid(f, Sr)
    assert res.grid is None
    assert res.grid_reduced is Sr
    res2 = evaluate_on_sparse_grid(f, Tr, previous=res)
    np.testing.assert_allclose(evals_non_rec, res2.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_chained_recycling():
    # the token can be chained through as many calls as needed
    f = lambda x: sum(x)
    N = 2
    S1, _ = create_sparse_grid(N, 2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    S2, _ = create_sparse_grid(N, 3, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    S3, _ = create_sparse_grid(N, 4, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    res = evaluate_on_sparse_grid(f, S1)
    res2 = evaluate_on_sparse_grid(f, S2, previous=res)
    res3 = evaluate_on_sparse_grid(f, S3, previous=res2)
    evals_non_rec = evaluate_on_sparse_grid(f, S3).evals
    np.testing.assert_allclose(evals_non_rec, res3.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_no_double_evaluation():
    # recycling a refinement must evaluate only the new points
    calls = []
    def f(x):
        calls.append(x.shape[1])
        return np.sum(x, axis=0, keepdims=True)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Sr = reduce_sparse_grid(S)
    Tr = reduce_sparse_grid(T)
    res = evaluate_on_sparse_grid(f, S)
    calls.clear()
    res2 = evaluate_on_sparse_grid(f, T, previous=res)
    assert len(calls) == 1
    assert calls[0] == res2.new_points.shape[1]
    assert calls[0] < Tr.knots.shape[1]
    evals_non_rec = evaluate_on_sparse_grid(lambda x: np.sum(x, axis=0, keepdims=True), T).evals
    np.testing.assert_allclose(evals_non_rec, res2.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_complex():
    # complex-valued f must be preserved through evaluation and recycling
    f = lambda x: (1 + 2j) * sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    evals_non_rec = evaluate_on_sparse_grid(f, T).evals
    res = evaluate_on_sparse_grid(f, S)
    res2 = evaluate_on_sparse_grid(f, T, previous=res)
    assert np.iscomplexobj(res2.evals)
    np.testing.assert_allclose(evals_non_rec, res2.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_previous_points():
    # PreviousPoints recycles from a raw accumulated point set via the
    # coordinate-based comparison
    f = lambda x: sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_non_rec = evaluate_on_sparse_grid(f, T).evals
    res_old = evaluate_on_sparse_grid(f, S)
    res = evaluate_on_sparse_grid(
        f, T, previous=make_previous_points(res_old.grid_reduced.knots, res_old.evals))
    np.testing.assert_allclose(evals_non_rec, res.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_recycle_from_points_wrapper():
    # recycle_from_points() is a readable alternative to PreviousPoints
    f = lambda x: sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    evals_non_rec = evaluate_on_sparse_grid(f, T).evals
    res_old = evaluate_on_sparse_grid(f, S)
    res = recycle_from_points(f, T,
                              points=res_old.grid_reduced.knots,
                              evals=res_old.evals)
    np.testing.assert_allclose(evals_non_rec, res.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_discard_points():
    # when the old grid is not a subset of the new one, points of the old grid
    # must be reported via discarded_points/discarded_in_previous (both fast
    # and slow path)
    f = lambda x: sum(x)
    N = 2
    S, _ = create_sparse_grid(N, 4, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, 3, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    res_old = evaluate_on_sparse_grid(f, S)

    # fast path: the token carries a full grid
    res = evaluate_on_sparse_grid(f, T, previous=res_old)
    assert np.size(res.discarded_in_previous) > 0
    np.testing.assert_allclose(
        res.discarded_points,
        res_old.grid_reduced.knots[:, res.discarded_in_previous], atol=1e-15)
    # discarded points must not appear in the new grid
    for p in res.discarded_points.T:
        assert not np.any(np.all(np.abs(Tr.knots - p[:, None]) < 1e-14, axis=0))

    # slow path: PreviousPoints token
    res_slow = evaluate_on_sparse_grid(
        f, T, previous=make_previous_points(res_old.grid_reduced.knots, res_old.evals))
    assert np.size(res_slow.discarded_in_previous) > 0
    np.testing.assert_allclose(
        res_slow.discarded_points,
        res_old.grid_reduced.knots[:, res_slow.discarded_in_previous], atol=1e-15)


def test_evaluate_on_sparse_grid_new_points_fields():
    # new_points/new_in_grid are populated on plain evaluation, None when
    # nothing is new
    f = lambda x: sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    res = evaluate_on_sparse_grid(f, T)
    np.testing.assert_allclose(res.new_points, res.grid_reduced.knots, atol=1e-15)
    np.testing.assert_array_equal(res.new_in_grid, np.arange(0, len(res.grid_reduced.weights)))
    assert res.discarded_points is None
    assert res.discarded_in_previous is None

    # recycling from the same grid: nothing new, nothing discarded.
    # (compare_sparse_grids requires the grids to differ, so use the
    # coordinate-based comparison via PreviousPoints here)
    res2 = evaluate_on_sparse_grid(
        f, T, previous=make_previous_points(res.grid_reduced.knots, res.evals))
    assert res2.new_points is None
    assert res2.discarded_points is None
    np.testing.assert_allclose(res.evals, res2.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_tol():
    # custom tol must be threaded through to the point comparison
    f = lambda x: sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    evals_non_rec = evaluate_on_sparse_grid(f, T).evals
    res = evaluate_on_sparse_grid(f, S)

    # fast path with custom tol
    res2 = evaluate_on_sparse_grid(f, T, previous=res, tol=1e-10)
    np.testing.assert_allclose(evals_non_rec, res2.evals, atol=1e-15)

    # slow path with custom tol
    res2_slow = recycle_from_points(
        f, T, points=res.grid_reduced.knots, evals=res.evals, tol=1e-10)
    np.testing.assert_allclose(evals_non_rec, res2_slow.evals, atol=1e-15)


def test_evaluate_on_sparse_grid_token_validation():
    # malformed tokens cannot be built
    f = lambda x: sum(x)
    N = 2
    S, _ = create_sparse_grid(N, 3, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Sr = reduce_sparse_grid(S)
    evals = evaluate_on_sparse_grid(f, Sr).evals

    # evals.shape[1] must match grid_reduced.knots.shape[1]
    with pytest.raises(ValueError):
        make_evaluation_result(evals[:, :-1], S, Sr)
    # grid_reduced must be a reduced sparse grid
    with pytest.raises(ValueError):
        make_evaluation_result(evals, S, S)
    # evals must be 2D
    with pytest.raises(ValueError):
        make_evaluation_result(evals[0, :], S, Sr)

    # PreviousPoints validation: shapes must agree; points.ndim == 2
    with pytest.raises(ValueError):
        make_previous_points(Sr.knots[:, :-1], evals)
    with pytest.raises(ValueError):
        make_previous_points(Sr.knots[0, :], evals)
    with pytest.raises(ValueError):
        make_previous_points(Sr.knots, evals[0, :])

    # previous of an unsupported type is rejected
    with pytest.raises(ValueError):
        evaluate_on_sparse_grid(f, S, previous=42)
    # non-callable f is rejected
    with pytest.raises(ValueError):
        evaluate_on_sparse_grid(42, S)
    # grid must be a sparse grid or a reduced sparse grid
    with pytest.raises(ValueError):
        evaluate_on_sparse_grid(f, 42)


def _sum_squared_test_func(x):
    """Helper function for parallel tests."""
    return np.sum(x**2, axis=0)

def test_evaluate_on_sparse_grid_with_parallel():
    """Test evaluate_on_sparse_grid with parallel context."""
    f = _sum_squared_test_func
    N = 2
    w = 4

    # Create grids
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)

    # Serial execution
    f_eval_serial = evaluate_on_sparse_grid(f, T).evals

    # Parallel execution with threshold met
    with ParallelContext(min_workload_size=10, max_workers=2) as ctx:
        f_eval_parallel = evaluate_on_sparse_grid(f, T, parallel_ctx=ctx).evals

    # Results should be identical
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)


def test_evaluate_on_sparse_grid_with_parallel_below_threshold():
    """Test evaluate_on_sparse_grid with parallel context below threshold."""
    f = lambda x: np.sum(x**2, axis=0)
    N = 2
    w = 2  # Small grid

    # Create small grid
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)

    # Serial execution
    f_eval_serial = evaluate_on_sparse_grid(f, T).evals

    # Parallel execution with threshold not met (high threshold)
    with ParallelContext(min_workload_size=1000, max_workers=2) as ctx:
        f_eval_parallel = evaluate_on_sparse_grid(f, T, parallel_ctx=ctx).evals

    # Results should be identical (both executed serially)
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)


def test_evaluate_on_sparse_grid_parallel_with_recycling():
    """Test evaluate_on_sparse_grid with parallel context and evaluation recycling."""
    f = _sum_squared_test_func
    N = 2
    w1 = 3
    w2 = 4

    # Create grids
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)

    # Serial execution with recycling
    res = evaluate_on_sparse_grid(f, S)
    f_eval_serial = evaluate_on_sparse_grid(f, T, previous=res).evals

    # Parallel execution with recycling
    with ParallelContext(min_workload_size=5, max_workers=2) as ctx:
        res_parallel = evaluate_on_sparse_grid(f, S, parallel_ctx=ctx)
        f_eval_parallel = evaluate_on_sparse_grid(f, T, previous=res_parallel,
                                                  parallel_ctx=ctx).evals

    # Results should be identical
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)


def test_evaluate_on_sparse_grid_parallel_disabled():
    """Test evaluate_on_sparse_grid with disabled parallel context."""
    f = lambda x: np.sum(x**2, axis=0)
    N = 2
    w = 4

    # Create grid
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)

    # Serial execution
    f_eval_serial = evaluate_on_sparse_grid(f, T).evals

    # Parallel execution but disabled
    with ParallelContext(min_workload_size=10, max_workers=2, enabled=False) as ctx:
        f_eval_parallel = evaluate_on_sparse_grid(f, T, parallel_ctx=ctx).evals

    # Results should be identical (both executed serially)
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)


def test_evaluate_on_sparse_grid_parallel_custom_condition():
    """Test evaluate_on_sparse_grid with custom parallel condition."""
    f = _sum_squared_test_func
    N = 2
    w = 4

    # Create grid
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)

    # Serial execution
    f_eval_serial = evaluate_on_sparse_grid(f, T).evals

    # Parallel execution with custom condition (always true)
    with ParallelContext(
        parallel_condition=lambda n_points, points: True,
        max_workers=2
    ) as ctx:
        f_eval_parallel = evaluate_on_sparse_grid(f, T, parallel_ctx=ctx).evals

    # Results should be identical
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)
