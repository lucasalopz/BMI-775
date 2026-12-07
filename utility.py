
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
import scipy.sparse as sp
from pathlib import Path
import pandas as pd

def import_data(file, N): 
    data = np.loadtxt(file)
    
    rows = data[:, 0].astype(int)
    cols = data[:, 1].astype(int)
    values = data[:, 2]
    
    M = coo_matrix(
        (values, (rows, cols)),
        shape=(N, N)
    ).tocsr()
    return M

import pandas as pd

def create_bed(N, bin_size, chromosome=1,
               output_file="simulated.bed"):

    bed = pd.DataFrame({
        "chromosome": chromosome,
        "start": np.arange(N) * bin_size,
        "end": (np.arange(N) + 1) * bin_size,
        "bin_id": np.arange(N)
    })

    bed.to_csv(
        output_file,
        sep="\t",
        header=False,
        index=False
    )
    
def save_contacts(A, output_file="simulated_contacts.txt"):
    A = A.tocoo()

    contacts = pd.DataFrame({
        "bin1_id": A.row,
        "bin2_id": A.col,
        "value": A.data
    })

    contacts.to_csv(
        output_file,
        sep="\t",
        header=False,
        index=False
    )

def random_zero(values, mask, fraction, rng):
        """Set an exact fraction of selected entries to zero."""

        if not 0 <= fraction <= 1:
            raise ValueError("Sparsity fractions must be between 0 and 1.")

        indices = np.flatnonzero(mask)

        n_zero = int(np.floor(fraction * len(indices) + 0.5))

        if n_zero > 0:
            selected = rng.choice(
                indices,
                size=n_zero,
                replace=False
            )
            values[selected] = 0

def symmetric_matrix(values, N, i, j):
        matrix = np.zeros((N, N), dtype=values.dtype)

        matrix[i, j] = values
        matrix[j, i] = values

        return matrix

def remove_self_loops(M):
    """
    Remove self-loops (to improve Louvain clustering)
    """
    # Check matrix is nxn and positive. 
    A = sp.csr_matrix(M, dtype=np.float64, copy=True)
    if A.shape[0] != A.shape[1] or not np.isfinite(A.data).all() or np.any(A.data < 0):
        raise ValueError("Matrix must be square and nonnegative.")
    A.setdiag(0)
    A.eliminate_zeros()
    return A
    