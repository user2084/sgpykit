# Grid Structures in sgpykit

This page describes how sgpykit represents sparse grids and tensor grids internally, how grids are stored, checked, and extended, and how complex-valued functions are handled.

## Overview

A **sparse grid** in sgpykit is a collection (vector) of **tensor grids** stored as MATLAB-style struct arrays. Each element of the vector corresponds to one multi-index $\mathbf{i} \in \mathcal{I}$ of the sparse grid index set. All grid-related functions (`create_sparse_grid`, `reduce_sparse_grid`, `evaluate_on_sparse_grid`, ...) operate on these structures.

Grids are *not* opaque objects: they are plain struct arrays whose fields you can inspect and extend. sgpykit provides helper functions to check whether a structure is a valid grid:

- [`sg.is_sparse_grid(S)`](../sgpykit/tools/type_and_property_check_functions/is_sparse_grid.py) — checks that the required tensor-grid fields are present
- [`sg.isreduced(Sr)`](../sgpykit/tools/type_and_property_check_functions/isreduced.py) — checks whether a structure is a reduced sparse grid
- [`sg.isequal_sparse_grids(...)`](../sgpykit/tools/type_and_property_check_functions/isequal_sparse_grids.py) / [`sg.isequal_tensor_grids(...)`](../sgpykit/tools/type_and_property_check_functions/isequal_tensor_grids.py) — structural comparison of two grids
- [`sg.is_tensor_grid(...)`](../sgpykit/tools/type_and_property_check_functions/is_tensor_grid.py)

## Tensor Grids Layout

Each tensor grid structure contains the following fields (also see [SGMK manual online](https://sites.google.com/view/sparse-grids-kit#h.p_IBOqq8I5k39K)):

- **idx**: the 0-based multi-index $\mathbf{i} \in \mathcal{I}\subset\mathbb{N}^N$ corresponding to the current tensor grid
- **knots**: matrix collecting the knots $\mathcal{T}_{\mathbf{i}}$, each knot being a row vector
- **weights**: vector of the quadrature weights $\omega_{m(\mathbf{i})}^{(\mathbf{j})}$ corresponding to the knots
- **size**: size of the tensor grid, i.e. the number of knots $M_{\mathbf{i}} = \prod_{n=0}^{N-1} m(i_n)$
- **knots_per_dim**: cell array with $N$ components, each component collecting in an array the set of one-dimensional knots $\mathcal{T}_{n, i_n}$ used to build the tensor grid
- **m**: vector collecting the number of knots used in each of the $N$ directions $m(\mathbf{i}) = [m(i_0), m(i_1), \ldots, m(i_{N-1})]$
- **coeff**: the coefficients $c_{\mathbf{i}}$ of the sparse grid in the combination technique formulas

A sparse grid is simply the vector (struct array) of these tensor grids, one element per multi-index $\mathbf{i} \in \mathcal{I}$; the combination coefficients `coeff` weight the contribution of each tensor grid to the overall approximation.

## Reduced Sparse Grids

Since different tensor grids in a sparse grid share knots, function values should be evaluated only once per unique point. [`sg.reduce_sparse_grid(S)`](../sgpykit/main/reduce_sparse_grid.py) merges the knots of all tensor grids into a single deduplicated set (within a tolerance, default `1e-14`) and returns a *reduced* sparse grid with the following fields:

- **knots**: matrix collecting the list of non-repeated knots, i.e., the set $\mathcal{T}_{\mathcal{I}}$
- **weights**: vector of quadrature weights corresponding to the knots above
- **size**: size of the sparse grid, i.e. the number of non-repeated knots
- **m**: 0-based index array that maps each knot of `Sr.knots` to their original position in `S.knots` (if they have been retained as unique representative of several repeated knots)
- **n**: 0-based index array that maps each knot of `S.knots` to `Sr.knots`

The typical workflow is:

```python
S, _ = sg.create_sparse_grid(N=N, w=w, knots=knots, lev2knots=sg.lev2knots_doubling)
Sr = sg.reduce_sparse_grid(S)               # deduplicated points
res = sg.evaluate_on_sparse_grid(f, Sr)     # evaluate once per unique point
# functions like interpolate/quadrature automatically map back via Sr.n
```

Note: `reduce_sparse_grid` detects coincident points up to a tolerance and can emit a warning ([`detect_insufficient_tolerance`](../sgpykit/src/detect_insufficient_tolerance.py)) if the tolerance seems too coarse for the knot magnitudes.

## Knots Convention

Knots (and in general points $\mathbf{y} \in \Gamma$) are **always stored as row vectors**. Sets of knots, such as `Sr.knots`, are stored as matrices where **each row is one knot** — i.e. a knot matrix of shape `(M, N)` collects `M` knots in `N` dimensions. This matches the SGMK convention and differs from some other Python libraries that use column-major point matrices.

## Structure Arrays and Extending Grids

In sgpykit these grids are stored as customizable MATLAB-like Structure Arrays (see [`sgpykit.util.struct_array`](../sgpykit/util/struct_array.py)). This means:

- Fields can be read and written per tensor grid: e.g. `S[0].coeff`, `S[0].knots`.
- **Additional user-defined fields can be attached** to a grid, e.g. `S[0].my_flag = True`, which is useful for bookkeeping in adaptive refinement workflows.
- Setting a new field on a struct array assigns it to all elements at once, keeping the array consistent.

## Complex-valued functions

sgpykit supports complex-valued target functions `f` directly, e.g. `f = lambda x: (1 + 2j) / (1 + np.sum(x, axis=0))` can be
passed straight to `sg.adapt_sparse_grid`, `sg.evaluate_on_sparse_grid`, `sg.interpolate_on_sparse_grid` and
`sg.quadrature_on_sparse_grid` without splitting real and imaginary parts. Notes:

- The Lagrange interpolation acts linearly on the real and imaginary parts, so complex function values are interpolated exactly.
- The adaptive refinement profit indicators are computed with the user-supplied `controls.op_vect`; with the default `op_vect` and complex-valued `f`, the ranking is based on the **real part** of the function values (the indicator is only used for ranking, so this does not affect correctness). For modulus-based ranking of complex errors, supply a custom `op_vect`, e.g. `lambda A, B: np.sqrt(np.sum(np.abs(A - B)**2, axis=0))`.
- Knots and quadrature weights are always real; complex *knots* are not supported.
