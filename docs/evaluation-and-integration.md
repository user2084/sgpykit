# Function Evaluation and Integration with Sparse Grids

Sparse grids provide an efficient way to approximate functions and compute weighted integrals in high-dimensional spaces. The key idea is to combine multiple tensor grids with different levels of resolution, leveraging the combination technique to reduce computational complexity while maintaining accuracy.

## Function Evaluation

To evaluate a function $f(\mathbf{y})$ using sparse grids:

1. **Create the sparse grid**: Use `create_sparse_grid` (or `create_sparse_grid_quick_preset`) to generate the multi-index set $\mathcal{I}$ and the corresponding tensor grids.
2. **Evaluate the function**: Use `evaluate_on_sparse_grid` to compute $f$ at all sparse grid knots. This returns a recyclable `EvaluationResult` containing the evaluations and grid metadata.
3. **Interpolate**: Use `interpolate_on_sparse_grid` to evaluate the sparse grid approximation at arbitrary points.

## Computing Weighted Integrals

To approximate the weighted integral $\int_{\Gamma} f(\mathbf{y}) \rho(\mathbf{y}) \,\mathrm{d}\mathbf{y}$:

1. **Create the sparse grid**: Use `create_sparse_grid` (or `create_sparse_grid_quick_preset`) to generate the multi-index set $\mathcal{I}$.
2. **Evaluate the function**: Use `evaluate_on_sparse_grid` to compute $f$ at all sparse grid knots.
3. **Compute the integral**: Use `quadrature_on_sparse_grid` to approximate the integral using the combination technique. Like evaluation, it can recycle previous results via `EvaluationResult` for increased efficiency.

The final approximation of the weighted integral can be written as:

$$
\int_{\Gamma} f(\mathbf{y}) \rho(\mathbf{y}) \,\mathrm{d}\mathbf{y} \approx \mathcal{Q}_{\mathcal{I}} = \sum_{\mathbf{i} \in \mathcal{I}} c_{\mathbf{i}} \sum_{\mathbf{j} \leq m(\mathbf{i})} f\left(\mathbf{y}_{m(\mathbf{i})}^{(\mathbf{j})}\right) \omega_{m(\mathbf{i})}^{(\mathbf{j})}
$$

where:
- $\mathcal{I}$ is the set of multi-indices defining the sparse grid
- $c_{\mathbf{i}}$ are the combination coefficients from the sparse grid construction
- $\mathbf{y}_{m(\mathbf{i})}^{(\mathbf{j})}$ are the grid points
- $\omega_{m(\mathbf{i})}^{(\mathbf{j})}$ are the quadrature weights associated with each grid point

This approach significantly reduces the number of function evaluations and quadrature points needed compared to full tensor grids, making it particularly useful for high-dimensional problems.

## Adaptive Sparse Grids

sgpykit implements the Gerstner-Griebel dimension-adaptive scheme through `adapt_sparse_grid`. This algorithm iteratively refines the grid by selecting the most profitable multi-indices based on profit indicators (L∞, weighted, integral-difference, etc.) and various other options.
