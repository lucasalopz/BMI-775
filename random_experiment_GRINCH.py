import csv
from pathlib import Path
import numpy as np
import pandas as pd
import json
from sklearn.metrics import adjusted_rand_score
import argparse
import time

def main(args):
    """ Assumes GRINCH has been run on simulated data
        generated from random_experiment.py.
        The Adjusted Rand Index (ARI) is calculated for each
        hyperparameter value of neighborhood size (epsilon;
        the argument -n in the GRINCH implementation). 

        Outputs a csv file containing ARI values for each experiment
        for each epsilon.
    """
    
    if args.output_file.lower().endswith(".txt"):
        raise ValueError("Input name without extension '.txt'.")

    epsilons = [
        500, 1000, 2000, 4000, 8000, 12500,
        20000, 30000, 50000, 75000, 100000,
        125000, 150000, 200000, 250000, 350000, 499500
    ]
    
    path = Path(f"simulation/N{args.N}/output/grinch_ARI.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    
    columns = ["pi1", "pi2", "seed"] + [
        f"GRINCH_{epsilon}" for epsilon in epsilons
    ]
    
    # Write column names only if the file is missing or empty
    write_header = not path.exists() or path.stat().st_size == 0

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
    
        if write_header:
            writer.writerow(columns)

        start = time.perf_counter()
        for (pi1, pi2) in args.pi:
            for seed in range(42, 62):
    
                experiment_name = (
                    f"{args.output_file}_pi1_{pi1}_pi2_{pi2}_seed{seed}_N{args.N}"
                )
    
                print(f"{experiment_name} in {time.perf_counter() - start} seconds")
    
                # Get cluster membership for each locus
                log = pd.read_csv(
                    f"simulation/N{N}/data/{experiment_name}.log",
                    sep="\t",
                    index_col="Parameter"
                )
    
                domain_membership = np.array(
                    json.loads(log.loc["Domain Membership", "Value"]),
                    dtype=int
                )

                
                GRINCH_ARI = []
                for epsilon in epsilons:
    
                    # Get GRINCH predicted membership for each locus
                    GRINCH_CLUST = np.loadtxt(
                        f"simulation/N{N}/output/grinch/{experiment_name}_n{epsilon}.cluster",
                        dtype=int,
                        usecols=1
                    )
    
                    GRINCH_ARI.append(
                        adjusted_rand_score(domain_membership, GRINCH_CLUST)
                    )
    
                # Append results
                writer.writerow([pi1, pi2, seed, *GRINCH_ARI])
                f.flush()
            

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