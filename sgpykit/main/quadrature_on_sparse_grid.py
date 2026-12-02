import numpy as np

from sgpykit.main.evaluate_on_sparse_grid import (
    EvaluationResult,
    PreviousPoints,
    evaluate_on_sparse_grid,
)
from sgpykit.tools.type_and_property_check_functions.isreduced import isreduced
from sgpykit.util import matlab


def quadrature_on_sparse_grid(f, grid, *, previous=None, tol=1e-14,
                              parallel_ctx=None):
    """
    Compute the integral of a function using a sparse grid.

    This function behaves similarly to `evaluate_on_sparse_grid`, but returns
    the approximated integral of the function. See `evaluate_on_sparse_grid`
    for more information on inputs.

    Parameters
    ----------
    f : callable or array_like
        Vectorized function handle (accepts an (N, n_points) matrix, returns
        (s, n_points)), or a matrix already containing the evaluations of the
        function on the reduced grid.
    grid : SparseGrid or reduced SparseGrid
        Grid to integrate on. Full grids are reduced internally.
    previous : EvaluationResult | PreviousPoints | None, keyword-only
        Recycling source — exactly one previous evaluation. The normal case
        is the result of the preceding call:
        ``Q2, res2 = quadrature_on_sparse_grid(f, T, previous=res)`` where
        ``res`` is an ``EvaluationResult`` (e.g. from
        ``evaluate_on_sparse_grid`` or a previous quadrature call). ``None``
        means plain evaluation.
    tol : float, keyword-only
        Two points are equal iff coordinate-wise distance is below tol
        (default 1e-14).
    parallel_ctx : ParallelContext, keyword-only, optional
        Context for parallel execution configuration.

    Returns
    -------
    res : float or ndarray
        Approximated integral of the function.
    result : EvaluationResult or None
        Recyclable result (the same token type used across the workflow), or
        ``None`` when ``f`` was given as an already-computed evaluations
        matrix.

    Notes
    -----
    Legacy call sites doing ``Q, _ = quadrature_on_sparse_grid(...)`` keep
    working; note that ``_`` is now an ``EvaluationResult`` whose evaluations
    live at ``_.evals``.
    """
    # res = QUADRATURE_ON_SPARSE_GRID(f,S), S being a reduced sparse grid and
    # f a matrix of evaluations already computed on it
    if matlab.isnumeric(f):
        if not isreduced(grid):
            raise ValueError('when quadrature_on_sparse_grid is called with '
                             'an evaluations matrix, grid must be a reduced '
                             'sparse grid')
        f = np.atleast_2d(f)
        if f.shape[1] != grid.knots.shape[1]:
            raise ValueError('f must have as many columns as grid has points')
        res = f @ np.transpose(grid.weights)
        return res, None

    result = evaluate_on_sparse_grid(f, grid, previous=previous, tol=tol,
                                      parallel_ctx=parallel_ctx)
    res = result.evals @ np.transpose(result.grid_reduced.weights)
    return res, result
