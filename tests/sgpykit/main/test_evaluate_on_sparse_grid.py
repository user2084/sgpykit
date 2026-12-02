import pytest
import numpy as np

from sgpykit import create_sparse_grid, reduce_sparse_grid, evaluate_on_sparse_grid, knots_uniform, lev2knots_lin, ParallelContext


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
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_non_rec, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    evals_old, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr)
    evals_rec, *_ = evaluate_on_sparse_grid(f, T,
                                            Sr=Tr,
                                            evals_old=evals_old,
                                            S_old=S,
                                            Sr_old=Sr)
    np.testing.assert_allclose(evals_non_rec, evals_rec, atol=1e-15)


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
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_non_rec, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    evals_old, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr)
    evals_rec, *_ = evaluate_on_sparse_grid(f, T,
                                            Sr=Tr,
                                            evals_old=evals_old,
                                            S_old=S,
                                            Sr_old=Sr)
    np.testing.assert_allclose(evals_non_rec, evals_rec, atol=1e-15)


def test_evaluate_on_sparse_grid_complex():
    # complex-valued f must be preserved through evaluation and recycling
    f = lambda x: (1 + 2j) * sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_non_rec, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    evals_old, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr)
    evals_rec, *_ = evaluate_on_sparse_grid(f, T,
                                            Sr=Tr,
                                            evals_old=evals_old,
                                            S_old=S,
                                            Sr_old=Sr)
    assert np.iscomplexobj(evals_rec)
    np.testing.assert_allclose(evals_non_rec, evals_rec, atol=1e-15)


def test_evaluate_on_sparse_grid_slow_path_matrix():
    # S_old=None and Sr_old given as a raw points matrix must use
    # lookup_merge_and_diff (coordinate-based comparison) and still recycle
    f = lambda x: sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_non_rec, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    evals_old, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr)
    evals_rec, *_ = evaluate_on_sparse_grid(f, T,
                                            Sr=Tr,
                                            evals_old=evals_old,
                                            S_old=None,
                                            Sr_old=Sr.knots)  # points matrix, not a reduced grid
    np.testing.assert_allclose(evals_non_rec, evals_rec, atol=1e-15)


def test_evaluate_on_sparse_grid_discard_points():
    # when the old grid is not a subset of the new one, points of the old grid
    # must be reported via discard_points/discard_list (both fast and slow path)
    f = lambda x: sum(x)
    N = 2
    S, _ = create_sparse_grid(N, 4, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, 3, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_old, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr)

    # fast path: S_old is a sparse grid
    *_, discard_points, discard_list = evaluate_on_sparse_grid(f, T,
                                                                Sr=Tr,
                                                                evals_old=evals_old,
                                                                S_old=S,
                                                                Sr_old=Sr)
    assert np.size(discard_list) > 0
    np.testing.assert_allclose(discard_points, Sr.knots[:, discard_list], atol=1e-15)
    # discarded points must not appear in the new grid
    for p in discard_points.T:
        assert not np.any(np.all(np.abs(Tr.knots - p[:, None]) < 1e-14, axis=0))

    # slow path: Sr_old as points matrix
    *_, discard_points_slow, discard_list_slow = evaluate_on_sparse_grid(f, T,
                                                                         Sr=Tr,
                                                                         evals_old=evals_old,
                                                                         S_old=None,
                                                                         Sr_old=Sr.knots)
    assert np.size(discard_list_slow) > 0
    np.testing.assert_allclose(discard_points_slow, Sr.knots[:, discard_list_slow], atol=1e-15)


def test_evaluate_on_sparse_grid_empty_previous():
    # (f, S, Sr, [], [], []) must behave like plain evaluation (SGMK interface)
    f = lambda x: sum(x)
    N, w = 2, 4
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)

    evals_plain, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    evals_empty, new_points, tocomp_list, discard_points, discard_list = evaluate_on_sparse_grid(
        f, T, Sr=Tr, evals_old=[], S_old=[], Sr_old=[])

    np.testing.assert_allclose(evals_plain, evals_empty, atol=1e-15)
    np.testing.assert_allclose(new_points, Tr.knots, atol=1e-15)
    np.testing.assert_array_equal(tocomp_list, np.arange(0, len(Tr.weights)))
    assert discard_points == []
    assert discard_list == []


def test_evaluate_on_sparse_grid_tol():
    # custom tol must be threaded through to the point comparison
    f = lambda x: sum(x)
    N, w1, w2 = 2, 3, 4
    S, _ = create_sparse_grid(N, w1, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    evals_non_rec, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    evals_old, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr)

    # fast path with custom tol
    evals_rec, *_ = evaluate_on_sparse_grid(f, T, Sr=Tr, evals_old=evals_old, S_old=S, Sr_old=Sr,
                                            tol=1e-10)
    np.testing.assert_allclose(evals_non_rec, evals_rec, atol=1e-15)

    # slow path with custom tol
    evals_rec_slow, *_ = evaluate_on_sparse_grid(f, T, Sr=Tr, evals_old=evals_old, S_old=None,
                                                 Sr_old=Sr.knots, tol=1e-10)
    np.testing.assert_allclose(evals_non_rec, evals_rec_slow, atol=1e-15)


def test_evaluate_on_sparse_grid_benchmark(benchmark):
    f = lambda x: sum(x)
    N = 8
    w = 6
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)

    def func(T, Tr):
        evals_1, *_ = evaluate_on_sparse_grid(f, T, Sr=Tr,
                                              evals_old=[], S_old=[], Sr_old=[],
                                              # SGMK interface, so []s have to be provided here
                                              )
        return evals_1[0]

    result = benchmark(func, T=T, Tr=Tr)
    np.testing.assert_almost_equal(sum(result), 0.0)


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
    Tr = reduce_sparse_grid(T)
    
    # Serial execution
    f_eval_serial, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    
    # Parallel execution with threshold met
    with ParallelContext(min_workload_size=10, max_workers=2) as ctx:
        f_eval_parallel, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr, parallel_ctx=ctx)
    
    # Results should be identical
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)


def test_evaluate_on_sparse_grid_with_parallel_below_threshold():
    """Test evaluate_on_sparse_grid with parallel context below threshold."""
    f = lambda x: np.sum(x**2, axis=0)
    N = 2
    w = 2  # Small grid
    
    # Create small grid
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    
    # Serial execution
    f_eval_serial, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    
    # Parallel execution with threshold not met (high threshold)
    with ParallelContext(min_workload_size=1000, max_workers=2) as ctx:
        f_eval_parallel, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr, parallel_ctx=ctx)
    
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
    Sr = reduce_sparse_grid(S)
    T, _ = create_sparse_grid(N, w2, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    
    # Serial execution with recycling
    evals_old, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr)
    f_eval_serial, *_ = evaluate_on_sparse_grid(f, T, Sr=Tr, evals_old=evals_old, S_old=S, Sr_old=Sr)
    
    # Parallel execution with recycling
    with ParallelContext(min_workload_size=5, max_workers=2) as ctx:
        evals_old_parallel, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Sr, parallel_ctx=ctx)
        f_eval_parallel, *_ = evaluate_on_sparse_grid(f, T, Sr=Tr, evals_old=evals_old_parallel, S_old=S, Sr_old=Sr, parallel_ctx=ctx)
    
    # Results should be identical
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)


def test_evaluate_on_sparse_grid_parallel_disabled():
    """Test evaluate_on_sparse_grid with disabled parallel context."""
    f = lambda x: np.sum(x**2, axis=0)
    N = 2
    w = 4
    
    # Create grid
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    
    # Serial execution
    f_eval_serial, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    
    # Parallel execution but disabled
    with ParallelContext(min_workload_size=10, max_workers=2, enabled=False) as ctx:
        f_eval_parallel, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr, parallel_ctx=ctx)
    
    # Results should be identical (both executed serially)
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)


def test_evaluate_on_sparse_grid_parallel_custom_condition():
    """Test evaluate_on_sparse_grid with custom parallel condition."""
    f = _sum_squared_test_func
    N = 2
    w = 4
    
    # Create grid
    T, _ = create_sparse_grid(N, w, lambda n: knots_uniform(n, -1, 1), lev2knots_lin)
    Tr = reduce_sparse_grid(T)
    
    # Serial execution
    f_eval_serial, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr)
    
    # Parallel execution with custom condition (always true)
    with ParallelContext(
        parallel_condition=lambda n_points, points: True,
        max_workers=2
    ) as ctx:
        f_eval_parallel, *_ = evaluate_on_sparse_grid(f, S=None, Sr=Tr, parallel_ctx=ctx)
    
    # Results should be identical
    np.testing.assert_allclose(f_eval_serial, f_eval_parallel, atol=1e-15)
