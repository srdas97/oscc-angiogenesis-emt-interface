import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

# =============================
# Publication style
# =============================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

# =============================
# Input / output
# =============================
indir = Path("results/step_8_mirna")
outdir = Path("results/final_figures/layer_08")
outdir.mkdir(parents=True, exist_ok=True)

bridge_file = indir / "mirna_bridge_correlations.csv"
program_file = indir / "mirna_program_correlations.csv"

bridge = pd.read_csv(bridge_file)
program = pd.read_csv(program_file)

print("Bridge file shape:", bridge.shape)
print("Program file shape:", program.shape)
print("Bridge columns:", bridge.columns.tolist())
print("Program columns:", program.columns.tolist())

# =============================
# Helper: detect columns
# =============================
def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

mirna_col_bridge = find_col(bridge, ["miRNA", "Mirna", "mirna", "Gene", "Name", "sample"])
mirna_col_program = find_col(program, ["miRNA", "Mirna", "mirna", "Gene", "Name", "sample"])

# Try common correlation column names
bridge_r_col = find_col(bridge, ["Bridge_r", "bridge_r", "r", "correlation", "Correlation", "Mean_abs_r"])
bridge_p_col = find_col(bridge, ["Bridge_p", "bridge_p", "p", "pvalue", "P-value", "Adjusted P-value"])

angio_r_col = find_col(program, ["Angio_r", "Angiogenesis_r", "Angiogenesis_score_r"])
emt_r_col = find_col(program, ["EMT_r", "EMT_score_r"])
angio_p_col = find_col(program, ["Angio_p", "Angiogenesis_p", "Angiogenesis_score_p"])
emt_p_col = find_col(program, ["EMT_p", "EMT_score_p"])

# =============================
# Fig 08A: miRNA correlation landscape if Angio/EMT columns exist
# =============================
if angio_r_col and emt_r_col:
    plot_df = program.dropna(subset=[angio_r_col, emt_r_col]).copy()

    fig, ax = plt.subplots(figsize=(5.2, 4.4))

    ax.scatter(
        plot_df[angio_r_col],
        plot_df[emt_r_col],
        s=18,
        alpha=0.55,
        linewidth=0
    )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_xlabel("miRNA correlation with angiogenesis score")
    ax.set_ylabel("miRNA correlation with EMT score")
    ax.set_title("miRNA–program correlation landscape")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        -0.16, 1.05, "A",
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left"
    )

    plt.tight_layout()
    fig.savefig(outdir / "Fig_08A_mirna_program_correlation_landscape.png", bbox_inches="tight")
    fig.savefig(outdir / "Fig_08A_mirna_program_correlation_landscape.pdf", bbox_inches="tight")
    fig.savefig(outdir / "Fig_08A_mirna_program_correlation_landscape.svg", bbox_inches="tight")
    plt.close(fig)

    # Top miRNAs by mean absolute program correlation
    plot_df["Mean_abs_program_r"] = plot_df[[angio_r_col, emt_r_col]].abs().mean(axis=1)
    top = plot_df.sort_values("Mean_abs_program_r", ascending=False).head(25)

    if mirna_col_program is None:
        mirna_col_program = plot_df.columns[0]

    top_bar = top.sort_values("Mean_abs_program_r", ascending=True)

    fig, ax = plt.subplots(figsize=(5.8, 6.2))

    ax.barh(
        top_bar[mirna_col_program].astype(str),
        top_bar["Mean_abs_program_r"]
    )

    ax.set_xlabel("Mean absolute program correlation")
    ax.set_ylabel("")
    ax.set_title("Top program-associated miRNAs")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        -0.16, 1.03, "B",
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left"
    )

    plt.tight_layout()
    fig.savefig(outdir / "Fig_08B_top_program_associated_mirnas.png", bbox_inches="tight")
    fig.savefig(outdir / "Fig_08B_top_program_associated_mirnas.pdf", bbox_inches="tight")
    fig.savefig(outdir / "Fig_08B_top_program_associated_mirnas.svg", bbox_inches="tight")
    plt.close(fig)

    top.to_csv(outdir / "Fig_08B_top_program_associated_mirnas_table.csv", index=False)

# =============================
# Fig 08C: bridge miRNA ranking if bridge r exists
# =============================
if bridge_r_col:
    plot_bridge = bridge.dropna(subset=[bridge_r_col]).copy()

    if mirna_col_bridge is None:
        mirna_col_bridge = plot_bridge.columns[0]

    plot_bridge["abs_bridge_r"] = plot_bridge[bridge_r_col].abs()
    top_bridge = plot_bridge.sort_values("abs_bridge_r", ascending=False).head(25)
    top_bridge_bar = top_bridge.sort_values("abs_bridge_r", ascending=True)

    fig, ax = plt.subplots(figsize=(5.8, 6.2))

    ax.barh(
        top_bridge_bar[mirna_col_bridge].astype(str),
        top_bridge_bar["abs_bridge_r"]
    )

    ax.set_xlabel("Absolute correlation with bridge score")
    ax.set_ylabel("")
    ax.set_title("Top bridge-associated miRNAs")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.text(
        -0.16, 1.03, "C",
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left"
    )

    plt.tight_layout()
    fig.savefig(outdir / "Fig_08C_top_bridge_associated_mirnas.png", bbox_inches="tight")
    fig.savefig(outdir / "Fig_08C_top_bridge_associated_mirnas.pdf", bbox_inches="tight")
    fig.savefig(outdir / "Fig_08C_top_bridge_associated_mirnas.svg", bbox_inches="tight")
    plt.close(fig)

    top_bridge.to_csv(outdir / "Fig_08C_top_bridge_associated_mirnas_table.csv", index=False)

print("Saved Layer 8 figures in:", outdir)
for f in sorted(outdir.glob("*")):
    print(" -", f)
