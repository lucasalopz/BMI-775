import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import argparse


#### Parsing Args
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--N",
        default=125,
        help="Number of bins to simulate.",
        type=int
    )
    args = parser.parse_args()
    N = args.N


    
# Load data
df = pd.read_csv(f"simulation/N{N}/output/grinch_ARI.csv")

# GRINCH columns sorted by epsilon value in bp
columns = sorted(
    [c for c in df.columns if c.startswith("GRINCH_")],
    key=lambda c: int(c.split("_")[1])
)

# Convert bp to kb for plotting
epsilon_bp = np.array([int(c.split("_")[1]) for c in columns])
epsilon_kb = epsilon_bp / 1000

# Create plot
fig, ax = plt.subplots(figsize=(13, 6))

colors = ["tab:blue", "tab:green"]

for ((pi1, pi2), group), color in zip(df.groupby(["pi1", "pi2"]), colors):
    q1 = group[columns].quantile(0.25).to_numpy()
    median = group[columns].median().to_numpy()
    q3 = group[columns].quantile(0.75).to_numpy()

    # Median line
    ax.plot(
        epsilon_kb,
        median,
        color=color,
        marker="o",
        markersize=4,
        label=fr"$\pi_1={pi1},\ \pi_2={pi2}$ (n={len(group)})"
    )

    # Interquartile range shading
    ax.fill_between(
        epsilon_kb,
        q1,
        q3,
        color=color,
        alpha=0.2
    )

# Log-scaled x-axis
ax.set_xscale("log")
ax.set_xticks(epsilon_kb)
ax.set_xticklabels(
    [f"{e:g}" for e in epsilon_kb],
    rotation=55,
    ha="right"
)
ax.xaxis.set_minor_locator(NullLocator())

# Labels and title
ax.set_xlabel(r"Neighborhood radius $\epsilon$ (kb)")
ax.set_ylabel("Adjusted Rand Index")
ax.set_title("GRINCH: median ARI and interquartile range")

ax.legend(frameon=False)
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(f"simulation/N{N}/output/GRINCH_ARI.png", dpi=300, bbox_inches="tight")
plt.show()