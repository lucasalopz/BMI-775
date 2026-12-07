from utility import save_contacts, random_zero, symmetric_matrix
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
import pandas as pd
import json
import scipy.sparse as sp

def simulate_hic(
    N=1000,
    bin_size = 500,
    c=np.log(20),
    c1=np.log(20),
    d=-0.4,
    z=1.2,
    k=10,
    lambda_min=0.5,
    lambda_max=1.0,
    pi1=0.1,
    pi2=0.2,
    seed=42,
    min_domain_size= 5
):
    """ Implemented as described in Liu Y, Lin S (2025) Can random
walking on a Hi-C contact matrix lead to data
quality improvement? An assessment. PLoS
One 20(9): e0327100. https://doi.org/10.1371/
journal.pone.0327100.
"""
    rng = np.random.default_rng(seed)

    # Step 1. Construct expected contact matrix A

    # Work with upper triangular entries (including diagonal)
    i, j = np.triu_indices(N)
    distance = j - i

    A_upper = np.empty(len(i), dtype=float)

    # Distance of Diagonal entries are all 0
    diagonal = distance == 0
    A_upper[diagonal] = np.exp(c1)

    # Off-diagonal follow power decay law
    off_diagonal = ~diagonal

    A_upper[off_diagonal] = np.exp(
        c + d * np.log(distance[off_diagonal])
    )

    # Step 2. Generate negative binomial background B

    if z < 1:
        raise ValueError("z must be >= 1 for this negative binomial model.")

    if np.isclose(z, 1.0):
        # Poisson limiting case
        B_upper = rng.poisson(A_upper)
    else:
        # NumPy parameterization:
        # mean = n*(1-p)/p
        # variance = n*(1-p)/p**2
        #
        # Setting variance = z*mean gives:
        # n = A/(z-1), p = 1/z

        nb_n = A_upper / (z - 1)
        nb_p = 1 / z

        B_upper = rng.negative_binomial(nb_n, nb_p)

    # Step 3. partition into k clusters

    # Minimum domain size

    if N < k * min_domain_size:
        raise ValueError(
            f"N={N} is too small for k={k} domains "
            f"with minimum size {min_domain_size}."
        )
    
    # Reserve the minimum size for every domain
    remaining = N - k * min_domain_size
    
    # Generate unequal random proportions
    alpha = 0.5  # Smaller values produce more variable domain sizes
    proportions = rng.dirichlet(np.full(k, alpha))
    
    # Distribute remaining bins according to those proportions
    extra_sizes = rng.multinomial(remaining, proportions)
    
    # Final domain sizes
    domain_sizes = min_domain_size + extra_sizes
    
    # Calculate boundaries
    boundaries = np.concatenate(([0], np.cumsum(domain_sizes)))
    
    # Assign domain labels
    domain_id = np.repeat(np.arange(k), domain_sizes)
    
    # One lambda per domain
    lambdas = rng.uniform(lambda_min, lambda_max, size=k)
    
    # Identify pairs belonging to the same domain
    within_domain = domain_id[i] == domain_id[j]


    # Step 4: Generate domain effect matrix D
    D_upper = np.zeros(len(i), dtype=np.int64)

    # D_ij ~ Poisson(lambda_b * B_ij)
    D_upper[within_domain] = rng.poisson(
        lambdas[domain_id[i[within_domain]]] *
        B_upper[within_domain]
    )

    # Combine background and domain effects
    E_upper = B_upper + D_upper

    # Step 5: Introduce sparsity

    outside_domain = ~within_domain

    # Different sparsity levels inside and outside domains
    random_zero(E_upper, within_domain, pi1, rng)
    random_zero(E_upper, outside_domain, pi2, rng)

    # Reconstruct symmetric matrices    
    E_upper_sparse = coo_matrix(
    (E_upper, (i, j)),
    shape=(N, N)
    ).tocsr()
    
    E_upper_sparse.eliminate_zeros()
    
    E_sparse = (
        E_upper_sparse
        + E_upper_sparse.T
        - sp.diags(E_upper_sparse.diagonal())
    ).tocoo()

    return {
    "E_sparse": E_sparse,
    "domain_id": domain_id,
    "boundaries": boundaries
}


def generate_data(N, bin_size, input_file, pi1, pi2, seed, minimum = 5, k = 10):
    # Create output directory if necessary
    Path(f"simulation/N{N}/data").mkdir(parents=True, exist_ok=True)

    # Simulate Hi-C matrix
    sim = simulate_hic(N, bin_size, seed = seed, k = k, min_domain_size = minimum, pi1 = pi1, pi2 = pi2)

    E_sparse = sim["E_sparse"]
    boundaries = sim["boundaries"]

    
    ##################################################
    # Save sparse matrix and bed file
    save_contacts(E_sparse, f"simulation/N{N}/data/{input_file}_N{N}.txt")

    create_bed(N, bin_size, output_file=f"simulation/N{N}/data/{input_file}_N{N}.bed")

    # Save metadata
    log = pd.DataFrame({
        "Parameter": ["Description", "Matrix shape", "Matrix format",  "N", "Minimum domain size", "Seed", "Domain Membership", "pi1", "pi2", "k", "Boundaries"],
        "Value": [
            "simulated HiC data",
            str(E_sparse.shape),
            getattr(E_sparse, "format", type(E_sparse).__name__),
            N,
            minimum,
            seed,
            json.dumps(sim["domain_id"].tolist()),
            pi1,
            pi2,
            k,
            json.dumps(np.asarray(boundaries).tolist())
        ]
    })
    
    # Save as tab separated text file
    log.to_csv(f"simulation/N{N}/data/{input_file}_N{N}.log", 
    sep="\t", 
    index=False)
    ##################################################
    
    return E_sparse, sim["domain_id"]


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