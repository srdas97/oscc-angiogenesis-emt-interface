#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

INFILE = "results/step_4_angio_emt/sample_quadrant_assignments.csv"
OUTDIR = Path("results/step_4_angio_emt")

COLORS = {
    "HH": "#d62728",  # red
    "HL": "#ff7f0e",  # orange
    "LH": "#1f77b4",  # blue
    "LL": "#2ca02c"   # green
}

def main():
    df = pd.read_csv(INFILE, index_col=0)

    plt.figure(figsize=(7, 7))

    for group, color in COLORS.items():
        sub = df[df["Angio_EMT_Group"] == group]
        plt.scatter(
            sub["Angiogenesis_score"],
            sub["EMT_score"],
            s=25,
            alpha=0.7,
            label=group,
            color=color
        )

    # Median lines
    plt.axvline(df["Angiogenesis_score"].median(), linestyle="--", color="black", alpha=0.6)
    plt.axhline(df["EMT_score"].median(), linestyle="--", color="black", alpha=0.6)

    plt.xlabel("Angiogenesis Program Score")
    plt.ylabel("EMT Program Score")
    plt.title("Angiogenesis–EMT Coupling in OSCC")
    plt.legend(title="Group")
    plt.tight_layout()

    plt.savefig(OUTDIR / "angio_emt_scatter.png", dpi=300)
    plt.close()

    print("Step 4B COMPLETE")
    print("Saved: angio_emt_scatter.png")

if __name__ == "__main__":
    main()
