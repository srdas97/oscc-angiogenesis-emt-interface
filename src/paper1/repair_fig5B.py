from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
INFILE = ROOT / "tables/paper1_nature/GSE30784_tumor_normal_program_effects.csv"
OUT = ROOT / "figures/paper1_individual_panels_v2/Figure5"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#88CCEE"
PINK = "#FC9272"
PURPLE = "#7A5195"
DARK = "#2F2F2F"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

d = pd.read_csv(INFILE)

print("Input:")
print(d.to_string(index=False))

# Keep logical biological order
order = ["Angiogenesis", "EMT", "Interface"]

# robust matching in case Program capitalization differs
d["_key"] = d["Program"].astype(str).str.lower()

lookup = {}
for _, r in d.iterrows():
    key = str(r["Program"]).lower()
    if "angio" in key:
        lookup["Angiogenesis"] = r
    elif key == "emt" or "emt" in key:
        lookup["EMT"] = r
    elif "interface" in key:
        lookup["Interface"] = r

rows = []
for prog in order:
    if prog in lookup:
        r = lookup[prog]
        rows.append({
            "Program": prog,
            "Effect": float(r["Rank_biserial_correlation"]),
            "P": float(r["pvalue"]),
            "FDR": float(r["FDR"]),
            "OSCC_median": float(r["OSCC_median"]),
            "Normal_median": float(r["Normal_median"]),
            "Median_difference": float(r["Median_difference_OSCC_minus_Normal"]),
            "OSCC_N": int(r["OSCC_N"]),
            "Normal_N": int(r["Normal_N"]),
        })

z = pd.DataFrame(rows)

colors = {
    "Angiogenesis": BLUE,
    "EMT": PINK,
    "Interface": PURPLE,
}

y = np.arange(len(z))[::-1]

fig, ax = plt.subplots(figsize=(7.2, 5.2))

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

for yi, (_, r) in zip(y, z.iterrows()):

    ax.hlines(
        yi,
        0,
        r["Effect"],
        color=colors[r["Program"]],
        linewidth=3
    )

    ax.scatter(
        r["Effect"],
        yi,
        s=110,
        color=colors[r["Program"]],
        edgecolor="black",
        linewidth=0.5,
        zorder=3
    )

    ax.text(
        r["Effect"] + 0.025,
        yi,
        f"r_rb = {r['Effect']:.3f}",
        va="center",
        fontsize=11,
        fontweight="bold"
    )

    ax.text(
        0.02,
        yi - 0.24,
        f"FDR = {r['FDR']:.2e}",
        va="center",
        fontsize=9.5
    )

ax.axvline(
    0,
    color=DARK,
    linewidth=1
)

ax.set_yticks(y)
ax.set_yticklabels(z["Program"], fontsize=12)

ax.set_xlim(
    min(-0.05, z["Effect"].min() - 0.1),
    min(1.05, z["Effect"].max() + 0.22)
)

ax.set_xlabel("Rank-biserial correlation\n(OSCC vs normal oral tissue)")

ax.set_title(
    "Angiogenesis, EMT and Interface programs are elevated in independent OSCC"
)

# Cohort annotation
if len(z):
    n_oscc = int(z.iloc[0]["OSCC_N"])
    n_normal = int(z.iloc[0]["Normal_N"])

    ax.text(
        0.98,
        0.03,
        f"GSE30784\nOSCC n = {n_oscc}\nNormal n = {n_normal}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(
            facecolor="white",
            edgecolor="black",
            boxstyle="round,pad=0.35"
        )
    )

fig.subplots_adjust(
    left=0.20,
    right=0.94,
    top=0.88,
    bottom=0.18
)

png = OUT / "Fig5B_geo_tumor_normal_program_effects.png"
pdf = OUT / "Fig5B_geo_tumor_normal_program_effects.pdf"

fig.savefig(
    png,
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    pdf,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("\nSaved:")
print(png)
print(pdf)

print("\nFIGURE 5B REPAIR COMPLETE")
