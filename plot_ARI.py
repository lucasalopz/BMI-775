import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

#### Parsing Args

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--N",
        default=1000,
        help="Number of bins to simulate.",
        type=int
    )
    args = parser.parse_args()
    N = args.N


### Import files

df = pd.read_csv(f"simulation/N{N}/output/sim_data_20seeds.txt", sep="\t")
df = df.drop_duplicates()

methods = [
    "original", "kr",
    "RW2", "RW3", "RW4",
    "MW2", "MW4", "MW7"
]

labels = [
    "Original", "KR",
    "RW2", "RW3", "RW4",
    "MW2", "MW4", "MW7"
]

groups = list(df.groupby(["pi1", "pi2"]))

x = np.arange(len(methods))
width = 0.36

algorithms = {
    "SPEC": "Spectral clustering",
    "LOUV": "Louvain clustering"
}

for algorithm, title in algorithms.items():

    fig, ax = plt.subplots(figsize=(12, 5.5))

    for i, ((pi1, pi2), group) in enumerate(groups):

        positions = x + (i - (len(groups)-1)/2) * width

        values = [
            group[f"{algorithm}_{m}"].dropna().to_numpy()
            for m in methods
        ]

        means = [v.mean() for v in values]

        # Bar chart of mean ARI
        ax.bar(
            positions,
            means,
            width=width * 0.95,
            alpha=0.65,
            label=fr"$\pi_1={pi1},\ \pi_2={pi2}$"
                  f" (n={len(group)})"
        )

        # Overlay box plots
        ax.boxplot(
            values,
            positions=positions,
            widths=width * 0.48,
            manage_ticks=False,
            zorder=3
        )

    ax.set_xticks(x, labels)
    ax.set_ylabel("Adjusted Rand index (ARI)")
    ax.set_xlabel("Preprocessing method")
    ax.set_title(title)
    ax.set_ylim(0, 1.05)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2,
        frameon=False
    )

    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        f"simulation/N{N}/output/{algorithm}_ARI.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

