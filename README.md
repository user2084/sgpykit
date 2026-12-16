# sgpykit

**sgpykit** is a Python library for constructing, manipulating, evaluating and analysing sparse‑grid surrogate models.
It implements a Python version of [Sparse Grids Matlab Kit](https://sites.google.com/view/sparse-grids-kit) (SGMK).

## **Key Features**

- **Grid Construction**: Multiple sparse grid rules (Total Degree, Hyperbolic Cross, Smolyak) with various knot types (Clenshaw-Curtis, Genz-Keister, Leja, Chebyshev, Legendre, Hermite, Laguerre) and custom level-to-knot mappings
- **Adaptive Refinement**: Dimension-adaptive algorithms that dynamically optimize grid resolution based on function behavior
- **Function Operations**: Efficient evaluation, interpolation, and quadrature computations
- **Derivative Computation**: Numerical gradients and Hessians from sparse grid approximations
- **Modal Representations**: Conversion to orthogonal polynomial expansions (Legendre, Chebyshev, Hermite, Laguerre, generalized Laguerre, Jacobi) and generalized Polynomial Chaos Expansions (gPCE) for uncertainty quantification
- **Sensitivity Analysis**: Sobol index computation to identify influential parameters in high-dimensional models
- **Visualization**: Specialized 2D/3D plotting for sparse grids and their interpolants
- **Grid Management**: Conversion between tensor/sparse grids, reduction of duplicate points, and index set manipulation
- **Polynomial Evaluation**: Comprehensive support for evaluating various polynomial bases in univariate and multivariate forms
- **Knot Generation**: Extensive collection of quadrature rules and probability distribution-based knot generation functions
- **Performance Optimization**: Efficient algorithms including point recycling and adaptive refinement strategies

**Restrictions of sgpykit:**

- It is mainly used to approximate multivariate functions, but it does **not** solve equations such as PDEs.
- sgpykit uses **Lagrange** polynomials. More general polynomial forms are possible, but their implementation is not a high priority right now.

## sgpykit Quickstart

Import sgpykit (install via github: `pip install git+https://github.com/uncertaintyhub/sgpykit` or see below):

```python
import sgpykit as sg
```

and start working with sparse grids like `sg.create_sparse_grid(...)` or `sg.create_sparse_grid_quick_preset(...)`.

- Tutorials are provided in the [tutorial](./tutorial) directory (e.g. [00-introduction.ipynb](./tutorial/00-introduction.ipynb), [01-evaluation.ipynb](./tutorial/01-evaluation.ipynb), [02-integration.ipynb](./tutorial/02-integration.ipynb) and [03-interpolation.ipynb](./tutorial/03-interpolation.ipynb), ...).
- sgpykit mainly uses numpy as backend. See [differences.md](./differences.md) for more information (relevant for MATLAB users).
- The online code documentation can be found on: <https://uncertaintyhub.github.io/sgpykit-doc/>


## Installation

The library has no compiled extensions and relies only on standard scientific Python packages (NumPy, SciPy and Matplotlib).

Install from GitHub:

```bash
pip install git+https://github.com/uncertaintyhub/sgpykit
```

or, if you use [uv](https://docs.astral.sh/uv/):

```bash
uv add git+https://github.com/uncertaintyhub/sgpykit
```

A typical local development installation workflow is:

```bash
# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate   # on Windows use `venv\Scripts\activate`

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install numpy scipy matplotlib
```

- Install sgpykit locally: `pip install -e .` (`-e` just makes a link to the source path instead of copying it)
- Or install via PyPI: Not available yet

Installation targets `[doc,test]` exist for installing optional dependencies (`notebook pytest-benchmark sphinx`).

If you prefer to use the package without installation, simply add the top‑level directory to ``PYTHONPATH`` environment variable and `import sgpykit` as shown below.

## Usage example

The following snippet creates a 2‑dimensional Smolyak sparse grid with Clenshaw‑Curtis points, 
evaluates a simple function on the grid, and then interpolates the surrogate at a set of random points.

```python
import numpy as np
import sgpykit as sg

# -------------------------------------------------
# 1. Define the 1‑D knot generator (Clenshaw‑Curtis)
# -------------------------------------------------
knots = lambda n: sg.knots_CC(n, -1, 1, 'nonprob')

# -------------------------------------------------
# 2. Build a sparse grid of level w = 3 in N = 2 dimensions
# -------------------------------------------------
N = 2  # number of variables
w = 3  # level (total degree)
# second return argument is unused (would contain multi-index set for the grid)
S,_ = sg.create_sparse_grid(N=N, w=w, knots=knots,
                            lev2knots=sg.lev2knots_doubling)
Sr = sg.reduce_sparse_grid(S)

# -------------------------------------------------
# 3. Evaluate a target function on the grid points
# -------------------------------------------------
fs = lambda x: np.exp(sum(x)) # or np.sum(x,axis=0) instead of sum(x)

# evaluate on the grid and get a recyclable EvaluationResult
res = sg.evaluate_on_sparse_grid(fs, Sr)
function_on_grid = res.evals

# -------------------------------------------------
# 4. Interpolate the surrogate at new locations
# -------------------------------------------------
Mnew = 5
Xnew = np.random.uniform(-1, 1, size=(N, Mnew))
y_pred = sg.interpolate_on_sparse_grid(S, Sr, function_on_grid, Xnew)

print('Interpolated values:', y_pred)
```

Other common workflows (adaptive refinement, Sobol index computation, modal conversion, derivative estimation) are built from the same set of core functions. 
See the Jupyter notebooks in the [tutorial](./tutorial) directory for more examples.

## Jupyter Notebook

### Installation

```bash
git clone https://github.com/uncertaintyhub/sgpykit
cd sgpykit
# Create a virtual environment if needed.
python -m venv .venv
source .venv/bin/activate
# install packages including notebook (Jupyter)
pip install numpy matplotlib scipy notebook ipympl
```

### Run

```bash
source .venv/bin/activate # if virtual env is used
jupyter lab # opens the browser with Jupyter
```

In the Jupyter file-browser navigate to `/tutorial` and open a notebook like `00-introduction.ipynb`.

## Documentation

- [Grid structures and complex-valued functions](./docs/grid-structures.md): how sparse and tensor grids are represented, reduced, and extended; knot conventions
- [Function evaluation and integration](./docs/evaluation-and-integration.md): evaluation, weighted integrals, and adaptive sparse grids
- [Parallel context](./docs/parallelcontext.md): parallel evaluation of target functions
- [Differences to SGMK/MATLAB](./differences.md)

## Development Status

This implementation is currently in **Alpha** and the API is not yet finalized. Expect potential changes in future releases.

**Key Areas for Improvement:**
- **Testing:** More comprehensive test coverage is needed. Also looking for case studies.
- **Performance:** A performance analysis is planned to enhance efficiency. User reports are very welcome.
- **Streamlining Code:** The current implementation retains some legacy structures from its direct port from **SGMK (MATLAB)**. Future releases will focus on:
  - Reducing unnecessary overhead.
  - Improving Pythonic efficiency while maintaining familiarity for **SGMK** users.

**Code & Documentation Notes:**
- Many internal comments are just a copy from the original **SGMK** (MATLAB) codebase.
- Function docstrings are written from a Python perspective but were initially generated with LLMs.
  The type information can be incorrect.
  A thorough review and refinement of documentation is planned. 

The visualisation part is not in the focus, but the common plot functionality from SGMK is already supported
(using matplotlib as backend).

## Contributing

Contributions are welcome. If you wish to add new code, improve documentation, or fix bugs:

1. Fork the repository.
2. Create a feature branch (`git checkout -b my‑feature`).
3. Ensure that existing tests pass and add tests for new functionality. Run `pytest` in the sgpykit root directory, for example: 
   - `PYTHONPATH=$(pwd) pytest --benchmark-skip -v tests` for a complete run of all tests
   - `PYTHONPATH=$(pwd) pytest -v ./tests/sgpykit/main/test_interpolate_on_sparse_grid.py` for a single test run
4. Submit a pull request with a clear description of the changes.

The package is organized like SGMK with a hierarchy of sub‑packages that separate low‑level algorithmic building blocks:

- **main**: This subpackage contains the core functions for creating, manipulating, and evaluating sparse grids, including adaptive refinement, interpolation, and visualization.
- **src**: This subpackage provides utility functions and core algorithms for sparse grid operations, such as combination technique, grid comparison, and modal tensor computation.
- **tools**: This subpackage offers a variety of helper functions and utilities, including polynomial evaluations, knot generation, and type checking for sparse grid operations.

There are also helper utilities (`sgpykit.util`). 

## Acknowledgments

Special thanks to the developers of the original MATLAB toolbox Sparse Grids Matlab Kit for their great work and for all their support on sgpykit.
