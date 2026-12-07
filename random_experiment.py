from generate_data import generate_data
from smoothen import smoothen
from sklearn.metrics import adjusted_rand_score
from clustering import *
import argparse
import time
from pathlib import Path
import pandas as pd

def main(args):
    """ Generates random data using seed.  
        Data matrix is smoothed and loci are clustered.
        The Adjusted Rand Index (ARI) is calculated. 
        20 experiments are performed using seeds 42-62. 

        Outputs a csv file containing ARI values for each experiment.
    """
    
    if args.output_file.lower().endswith(".txt"):
        raise ValueError("Input name without extension '.txt'.")
    start = time.perf_counter()
    for (pi1,pi2) in args.pi:
        for seed in range(42, 62, 1):
            experiment_name = (f"{args.output_file}_pi1_{pi1}_pi2_{pi2}_seed{seed}")
            print(f"{experiment_name} in {time.perf_counter() - start} seconds")
            print(f"seed: {seed}")
            E_sparse, domain_membership = generate_data(N=args.N,
                                                        bin_size = args.bin_size,
                                                        seed=seed,
                                                        input_file= experiment_name,
                                                        pi1 = pi1, 
                                                        pi2 = pi2
                                                       )
        
            M_kr, RW_SMOOTHED, MW_SMOOTHED = smoothen(E_sparse, 
                                                      N=args.N,
                                                      experiment_name = experiment_name
                                                     )
            
            SPEC_CLUST, LOUV_CLUST = clustering(E_sparse, M_kr, RW_SMOOTHED, MW_SMOOTHED, seed)
            SPEC_ARI, LOUV_ARI = calculate_ARI(domain_membership, SPEC_CLUST, LOUV_CLUST)
    
            create_csv(f"simulation/N{args.N}/output/{args.output_file}.txt", 
                       SPEC_ARI, 
                       LOUV_ARI, 
                       pi1, 
                       pi2,
                       seed
                      )
           
def calculate_ARI(true_labels, SPEC_CLUST, LOUV_CLUST):
    return (
        calculate_clusters(true_labels, SPEC_CLUST),
        calculate_clusters(true_labels, LOUV_CLUST)
    )


def calculate_clusters(true_labels, clusters):
    return [
        adjusted_rand_score(true_labels, clusters[0]),
        adjusted_rand_score(true_labels, clusters[1]),
        [adjusted_rand_score(true_labels, c) for c in clusters[2]],
        [adjusted_rand_score(true_labels, c) for c in clusters[3]]
    ]

    
def clustering(E_sparse, M_kr, RW_SMOOTHED, MW_SMOOTHED, seed):
    SPEC_CLUST_RW = []
    SPEC_CLUST_MW = []
    SEC_CLUST_original = spectral_clustering(E_sparse, seed=seed)
    SEC_CLUST_kr = spectral_clustering(M_kr, seed=seed)

    for matrix in RW_SMOOTHED:
        SPEC_CLUST_RW.append(spectral_clustering(matrix, seed=seed))
    for matrix in MW_SMOOTHED:
        SPEC_CLUST_MW.append(spectral_clustering(matrix, seed=seed))

    LOUV_CLUST_RW = []
    LOUV_CLUST_MW = []
    LOUV_CLUST_original = louvain_clustering(E_sparse, seed=seed)
    LOUV_CLUST_kr = louvain_clustering(M_kr, seed=seed)
    
    for matrix in RW_SMOOTHED:
        LOUV_CLUST_RW.append(louvain_clustering(matrix, seed=seed))
    for matrix in MW_SMOOTHED:
        LOUV_CLUST_MW.append(louvain_clustering(matrix, seed=seed))
        
    SPEC_CLUST = [SEC_CLUST_original, SEC_CLUST_kr, SPEC_CLUST_RW, SPEC_CLUST_MW]
    LOUV_CLUST = [LOUV_CLUST_original, LOUV_CLUST_kr, LOUV_CLUST_RW, LOUV_CLUST_MW]
    return SPEC_CLUST, LOUV_CLUST
    
def create_csv(path, SPEC_ARI, LOUV_ARI, pi1, pi2, seed):
    """Append ARI results to a tab separated file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        f"{method}_{smoothing}"
        for method in ["SPEC", "LOUV"]
        for smoothing in [
            "original", "kr",
            "RW2", "RW3", "RW4",
            "MW2", "MW4", "MW7"
        ]
    ]

    values = [ 
        SPEC_ARI[0], SPEC_ARI[1],
        *SPEC_ARI[2], *SPEC_ARI[3], 
        LOUV_ARI[0], LOUV_ARI[1],
        *LOUV_ARI[2], *LOUV_ARI[3]
    ]
    columns = ["pi1"] + ["pi2"] + ["seed"] + columns
    values = [pi1] + [pi2] + [seed] + values
    df = pd.DataFrame([values], columns=columns)

    ## append to csv if it already exists
    df.to_csv(
        path,
        sep="\t",
        mode="a",
        index=False,
        header=not path.exists() or path.stat().st_size == 0
    )
    
def parse_tuple(s):
    # convert the args input string pi1,pi2 into a tuple of numbers: (pi1,pi2)
    return tuple(map(float, s.split(",")))
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--N",
        default=1000,
        help="Number of bins to simulate.",
        type=int
    )
    parser.add_argument(
        "--bin_size",
        default=500,
        help="Number of bins to simulate.",
        type=int
    )
    parser.add_argument("--pi", 
                        type=parse_tuple, 
                        nargs="+",
                        required=True
                       )

    parser.add_argument(
        "--output_file",
        default="sim_data_20seeds",
        help="name of file containing generated data (without extension).",
        type=str
    )
    main(parser.parse_args())