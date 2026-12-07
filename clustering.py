from utility import remove_self_loops
import igraph as ig
from sklearn.cluster import SpectralClustering
import numpy as np
import scipy.sparse as sp
import random

def spectral_clustering(M, n_clusters=10, seed=42):
    
    A = remove_self_loops(M) # checks A is positive
                            # removing self-loops itself is redundant
    A = ((A + A.T) * 0.5).tocsr() # ensure symmetry (is automatically done otherwise) 
    
    if not 1 <= n_clusters < A.shape[0]:
        raise ValueError("Require 1 <= n_clusters < number of bins.")
        
    if n_clusters == 1: ## Trivial case
        return np.zeros(A.shape[0], dtype=int)
        
    return SpectralClustering(
        n_clusters=n_clusters, affinity="precomputed", eigen_solver="arpack",
        assign_labels="kmeans", random_state=seed
    ).fit_predict(A)

def louvain_clustering(M, resolution=1.0, seed=42):
    A = remove_self_loops(M)
    A = ((A + A.T) * 0.5).tocsr()

    if resolution <= 0:
        raise ValueError("Resolution must be positive.")

    if A.nnz == 0:  # Trivial case
        return np.arange(A.shape[0])

    ig.set_random_number_generator(random.Random(seed))

    G = ig.Graph.Weighted_Adjacency(
        sp.triu(A, k=1, format="coo"),
        mode="upper",
        attr="weight",
        loops=False
    )

    communities = G.community_multilevel(
        weights="weight",
        resolution=resolution
    )

    return np.asarray(communities.membership, dtype=int)