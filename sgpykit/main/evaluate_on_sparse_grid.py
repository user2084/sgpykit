from typing import NamedTuple

import numpy as np

from sgpykit.src.compare_sparse_grids import compare_sparse_grids
from sgpykit.src.lookup_merge_and_diff import lookup_merge_and_diff
from sgpykit.main.reduce_sparse_grid import reduce_sparse_grid
from sgpykit.tools.type_and_property_check_functions.is_sparse_grid import is_sparse_grid
from sgpykit.tools.type_and_property_check_functions.isreduced import isreduced
from sgpykit.util.parallel import ParallelContext


class EvaluationResult(NamedTuple):
    """Result of evaluate_on_sparse_grid.

    Self-contained: passing it as ``previous=`` to the next call recycles its
    evaluations. Immutable and validated at creation by the module-level
    factory function ``make_evaluation_result`` (a NamedTuple body cannot
    define ``__new__`` on Python >= 3.14).

    Fields
    ------
    evals : ndarray
        Evaluations on the grid, shape (s, n_points).
    grid : sparse grid or None
        The sparse grid the evals belong to, or None if the caller passed a
        reduced grid (full grids cannot be reconstructed from reduced ones).
    grid_reduced : reduced sparse grid
        Reduced version of grid.
    new_points : ndarray or None
        Points evaluated anew w.r.t. ``previous`` (None if none).
    new_in_grid : ndarray or None
        Column indices of new_points in grid_reduced.knots.
    discarded_points : ndarray or None
        Points of ``previous`` not present in this grid (None if none).
    discarded_in_previous : ndarray or None
        Column indices of discarded_points in previous's knots.

    Notes
    -----
    Full positional unpacking is not part of the contract (fields may grow);
    only ``res.evals`` / ``res, *_ = res`` are.
    """
    evals: object = None
    grid: object = None
    grid_reduced: object = None
    new_points: object = None
    new_in_grid: object = None
    discarded_points: object = None
    discarded_in_previous: object = None


def make_evaluation_result(evals, grid, grid_reduced, new_points=None,
                           new_in_grid=None, discarded_points=None,
                           discarded_in_previous=None):
    """Validated factory for :class:`EvaluationResult`.

    Cheap validation at construction (always on):
    ``evals.shape[1] == grid_reduced.knots.shape[1]``.
    """
    evals = np.asarray(evals)
    if evals.ndim != 2:
        raise ValueError('evals must be a 2D array of shape (s, n_points)')
    if grid_reduced is None or not isreduced(grid_reduced):
        raise ValueError('grid_reduced must be a reduced sparse grid')
    if evals.shape[1] != grid_reduced.knots.shape[1]:
        raise ValueError(
            'evals has %d columns but grid_reduced.knots has %d: they must agree'
            % (evals.shape[1], grid_reduced.knots.shape[1])
        )
    return EvaluationResult(evals, grid, grid_reduced, new_points,
                            new_in_grid, discarded_points,
                            discarded_in_previous)


class PreviousPoints(NamedTuple):
    """Recycling source from raw points (escape hatch).

    For accumulated point sets that are not a grid, e.g. ``adapt_sparse_grid``'s
    non-nested mode ("all points ever visited"). Uses the coordinate-based
    comparison. Normal users pass an EvaluationResult instead. Build it via
    the module-level factory function ``make_previous_points`` (a NamedTuple
    body cannot define ``__new__`` on Python >= 3.14).

    Fields
    ------
    points : ndarray
        Knots matrix, shape (n_dimensions, n_old_points), columns are points.
    evals : ndarray
        Function values at those points, shape (s, n_old_points).
    """
    points: object = None
    evals: object = None


def make_previous_points(points, evals):
    """Validated factory for :class:`PreviousPoints`.

    Validation: shapes must agree; points.ndim == 2.
    """
    points = np.asarray(points)
    evals = np.asarray(evals)
    if points.ndim != 2:
        raise ValueError('points must be a 2D matrix of shape (n_dimensions, n_points)')
    if evals.ndim != 2 or evals.shape[1] != points.shape[1]:
        raise ValueError(
            'evals must be a 2D array whose second dimension matches the number of points'
        )
    return PreviousPoints(points, evals)


def evaluate_on_sparse_grid(f, grid, *, previous=None, tol=1e-14,
                            parallel_ctx=None):
    """
    Evaluate a function on a sparse grid, optionally recycling evaluations
    from a previous call.

    Parameters
    ----------
    f : callable
        Vectorized: accepts an (N, n_points) matrix (points as columns) and
        returns an (s, n_points) array. A scalar-returning f only works
        because of an ``np.atleast_2d`` rescue; prefer fully vectorized
        functions.
    grid : SparseGrid or reduced SparseGrid
        Grid to evaluate on. Full grids are reduced internally. Either input
        form yields a fully recyclable token (see "Fast recycling for all
        tokens"); passing the full grid additionally enables the multiindex
        fast path when the same grid object is refined later.
    previous : EvaluationResult | PreviousPoints | None, keyword-only
        Recycling source — exactly one previous evaluation. The normal case
        is the result of the preceding call:
        ``res2 = evaluate_on_sparse_grid(f, T, previous=res)``.
        ``PreviousPoints(points, evals)`` recycles from a raw accumulated
        point set. ``None`` means plain evaluation. Passing values computed
        by a *different* f is the caller's responsibility — no check is
        performed (callable equality cannot be verified reliably).
    tol : float, keyword-only
        Two points are equal iff coordinate-wise distance is below tol
        (default 1e-14).
    parallel_ctx : ParallelContext, keyword-only, optional
        Optional parallel execution context for new-point evaluations.

    Returns
    -------
    EvaluationResult
        Self-contained, recyclable result (see ``EvaluationResult``).

    Notes
    -----
    Usage — no bookkeeping required::

        res = evaluate_on_sparse_grid(f, S)                # plain evaluation
        res2 = evaluate_on_sparse_grid(f, T, previous=res)  # fast-path recycling
        res3 = evaluate_on_sparse_grid(f, U, previous=res2) # chain as long as needed

    When ``previous`` is an ``EvaluationResult`` carrying a full grid, the
    cheap multiindex comparison (``compare_sparse_grids``) is used; otherwise
    (reduced grid token or ``PreviousPoints``) the coordinate-based
    comparison (``lookup_merge_and_diff``) runs. In every case the
    comparison is against exactly one old grid: one-old-grid-sized cost.
    """
    if not callable(f):
        raise ValueError('f must be callable')

    # a single `grid` parameter: full grids are reduced internally, passing a
    # reduced grid directly is allowed
    if isreduced(grid):
        Sr = grid
        S = None
    elif is_sparse_grid(grid):
        S = grid
        Sr = reduce_sparse_grid(S, tol)
    else:
        raise ValueError(
            'grid must be a sparse grid or a reduced sparse grid'
        )

    if previous is None:
        return _evaluate_uncached(f, S, Sr, parallel_ctx=parallel_ctx)

    if isinstance(previous, PreviousPoints):
        pts_list_old = previous.points
        evals_old = previous.evals
        pts_list = Sr.knots
        tocomp_list, recycle_list, recycle_list_old, discard_list = \
            lookup_merge_and_diff(pts_list.T, pts_list_old.T, tol)
    elif isinstance(previous, EvaluationResult):
        evals_old = previous.evals
        pts_list = Sr.knots
        if previous.grid is not None:
            # fast path: the token carries both the old full grid and its
            # reduced version, so compare_sparse_grids (multiindex based,
            # pure integer comparison) can run
            tocomp_list, recycle_list, recycle_list_old, discard_list = \
                compare_sparse_grids(S, Sr, previous.grid,
                                      previous.grid_reduced, tol)
        else:
            # the token was built from a reduced grid: coordinate-based
            # comparison against exactly one old grid
            tocomp_list, recycle_list, recycle_list_old, discard_list = \
                lookup_merge_and_diff(pts_list.T,
                                       previous.grid_reduced.knots.T, tol)
    else:
        raise ValueError(
            'previous must be None, an EvaluationResult or a PreviousPoints'
        )

    new_points = pts_list[:, tocomp_list]
    discard_points = None if np.size(discard_list) == 0 \
        else (pts_list_old if isinstance(previous, PreviousPoints)
              else previous.grid_reduced.knots)[:, discard_list]

    N = pts_list.shape[1]
    s = evals_old.shape[0]

    # infer dtype from previous evaluations so complex-valued functions survive
    # recycling
    f_eval = np.zeros((s, N), dtype=evals_old.dtype)

    # parallel_ctx.execute() falls back to serial when conditions are not met
    # or no context is given, so a single call suffices here
    points = new_points
    if parallel_ctx is not None:
        evals_new = np.atleast_2d(parallel_ctx.execute(f, points))
    else:
        evals_new = np.atleast_2d(f(points))

    f_eval[:, tocomp_list] = evals_new
    f_eval[:, recycle_list] = evals_old[:, recycle_list_old]

    return make_evaluation_result(
        f_eval, S, Sr,
        new_points if np.size(tocomp_list) > 0 else None,
        tocomp_list,
        discard_points,
        None if np.size(discard_list) == 0 else discard_list,
    )


def recycle_from_points(f, grid, *, points, evals, tol=1e-14,
                        parallel_ctx=None):
    """Readable alternative to ``previous=PreviousPoints(points, evals)``.

    Identical to ``evaluate_on_sparse_grid(f, grid, previous=PreviousPoints(
    points, evals), tol=tol, parallel_ctx=parallel_ctx)`` — a thin, explicit
    wrapper kept because it reads better at call sites that recycle from an
    accumulated point set. Both forms stay supported; the polymorphic
    ``previous=`` remains the single-argument form.

    Parameters
    ----------
    f : callable
        Vectorized function, see ``evaluate_on_sparse_grid``.
    grid : SparseGrid or reduced SparseGrid
        Grid to evaluate on.
    points : ndarray, keyword-only
        Knots matrix, shape (n_dimensions, n_old_points), columns are points.
    evals : ndarray, keyword-only
        Function values at those points, shape (s, n_old_points).
    tol : float, keyword-only
        Two points are equal iff coordinate-wise distance is below tol.
    parallel_ctx : ParallelContext, keyword-only, optional
        Optional parallel execution context for new-point evaluations.

    Returns
    -------
    EvaluationResult
        Self-contained, recyclable result.
    """
    return evaluate_on_sparse_grid(
        f, grid, previous=make_previous_points(points, evals),
        tol=tol, parallel_ctx=parallel_ctx
    )


def _evaluate_uncached(f, S, Sr, parallel_ctx=None):
    """
    Evaluate a function on a reduced sparse grid without recycling previous
    evaluations.

    Parameters
    ----------
    f : callable
        Function to evaluate.
    S : sparse grid or None
        Full grid the result token should carry (enables the multiindex fast
        path on later recycling), or None if only the reduced grid is known.
    Sr : reduced sparse grid
        Reduced sparse grid structure.
    parallel_ctx : ParallelContext, optional
        Context for parallel execution configuration.

    Returns
    -------
    EvaluationResult
        Token with all points marked as new.
    """
    points = Sr.knots

    # Use parallelization if context provided and conditions met
    if parallel_ctx is not None and parallel_ctx.should_use_parallel(points.shape[1], points):
        output = np.atleast_2d(parallel_ctx.execute(f, points))
    else:
        output = np.atleast_2d(f(points))

    return make_evaluation_result(
        output, S, Sr,
        points,
        np.arange(0, len(Sr.weights)),
        None,
        None,
    )
