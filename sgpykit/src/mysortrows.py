import numpy as np


def mysortrows_stable(A, tol=1e-14): #, i=None, i_ord=None, n=None):
    """
    Similar to Matlab builtin function sortrows. Given a matrix A
    of real numbers, sorts the rows in lexicographic order; entries
    that differ less than Tol are treated as equal (default Tol is 1e-14).

    Parameters
    ----------
    A : array_like
        Input matrix to be sorted.
    tol : float, optional
        Tolerance used to identify coincident entries (default 1e-14).

    Returns
    -------
    B : ndarray
        Sorted matrix.
    idx : ndarray
        Index vector such that A[idx,:] = B.
    """
    # usage:
    #   [B,i]=mysortrows(A,Tol)
    #   input
    #     A: input matrix
    #     Tol: (optional) tolerance used to identify coincident entries
    #          (default 1e-14)
    #   output
    #     B: sorted matrix
    #     i: index vector such that A[i,:]=B

    ## REIMPLEMENTATION for mysortrows
    a = np.atleast_2d(A)
    rounded_matrix = np.round(a / tol) * tol
    idx = np.lexsort(rounded_matrix.T[::-1]) # 0-based idx
    B = rounded_matrix[idx]
    return B, idx


def mysortrows(A, tol=1e-14):
    """
    Sort the rows of a matrix in lexicographic order with a tolerance.

    Given a matrix A of real numbers, sorts the rows in lexicographic order.
    Entries that differ less than Tol are treated as equal (default Tol is 1e-14).

    Parameters
    ----------
    A : array_like
        Input matrix to be sorted.
    tol : float, optional
        Tolerance used to identify coincident entries (default 1e-14).

    Returns
    -------
    B : ndarray
        Sorted matrix.
    idx : ndarray
        Index vector such that A[idx,:] = B.
    """
    a = np.atleast_2d(A)
    n_rows, n_cols = a.shape

    # Handle empty matrix
    if n_rows == 0:
        return a, np.array([], dtype=np.int64)

    # Start with one block containing all row indices (0-based). The block
    # splitting algorithm (its tol-chaining equality is the matching
    # semantics both reduce_sparse_grid and lookup_merge_and_diff rely on)
    # stays, but each block split is a numpy operation instead of a Python
    # `sorted()` with a lambda key and a per-element loop.
    blocks = [np.arange(n_rows)]

    # Process each column left-to-right
    for col in range(n_cols):
        new_blocks = []
        for block in blocks:
            if block.size <= 1:
                new_blocks.append(block)
                continue

            # Sort block by current column (STABLE SORT)
            block_sorted = block[np.argsort(a[block, col], kind='stable')]

            # Split into sub-blocks where consecutive rows are within Tol.
            # Group boundaries: consecutive sorted values whose difference
            # exceeds tol start a new sub-block.
            vals = a[block_sorted, col]
            if block_sorted.size == 1:
                new_blocks.append(block_sorted)
                continue
            boundaries = np.flatnonzero(np.abs(np.diff(vals)) > tol)
            # start index of each sub-block within block_sorted
            starts = np.concatenate(([0], boundaries + 1))
            new_blocks.extend(np.split(block_sorted, starts[1:]))

        blocks = new_blocks  # Proceed to next column with new blocks

    # Flatten blocks to get sorted row indices (blocks keep the column-sorted
    # order internally, so concatenating them in order yields the sorted
    # permutation)
    sorted_indices = np.concatenate(blocks)
    B = a[sorted_indices, :]
    idx = sorted_indices
    return B, idx
