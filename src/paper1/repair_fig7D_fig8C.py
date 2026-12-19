from pathlib import Path
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = ROOT / "tables" / "paper1_nature"
STATS = ROOT / "results" / "paper1_frozen" / "statistical_qc"
OUT = ROOT / "figures" / "paper1_individual_panels_v2"

PURPLE = "#7A5195"
BLUE = "#88CCEE"
RED = "#D95F59"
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
    "legend.fontsize": 10.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def norm(x):
    return re.sub(r"[^a-z0-9]+", "_", str(x).strip().lower()).strip("_")

def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def save(fig, folder, stem):
    folder = OUT / folder
    folder.mkdir(parents=True, exist_ok=True)
    png = folder / f"{stem}.png"
    pdf = folder / f"{stem}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", png)
    print("Saved:", pdf)

# ============================================================
# FIGURE 7D
# Use the already-frozen Cox results. DO NOT refit models.
# ============================================================

coxfile = TABLES / "interface_cox_models.csv"
d = pd.read_csv(coxfile)

wanted = [
    "Interface_multivariable_stage",
    "Interface_multivariable_nodal"
]

z = d[d["Model"].isin(wanted)].copy()

# Keep clinically interpretable terms.
allowed = [
    "Interface_score",
    "Age_years",
    "Male",
    "Stage_advanced",
    "N_positive"
]
z = z[z["Term"].isin(allowed)].copy()

pretty_model = {
    "Interface_multivariable_stage": "Stage-adjusted",
    "Interface_multivariable_nodal": "Nodal-adjusted"
}

pretty_term = {
    "Interface_score": "Interface score",
    "Age_years": "Age",
    "Male": "Male",
    "Stage_advanced": "Advanced stage",
    "N_positive": "Node positive"
}

z["label"] = [
    f"{pretty_model[m]}: {pretty_term.get(t,t)}"
    for m,t in zip(z["Model"], z["Term"])
]

z = z.reset_index(drop=True)
y = np.arange(len(z))[::-1]

fig, ax = plt.subplots(figsize=(8.4, 6.4))
clean_ax(ax)

ax.errorbar(
    z["HR"],
    y,
    xerr=[
        z["HR"] - z["CI95_low"],
        z["CI95_high"] - z["HR"]
    ],
    fmt="o",
    color=PURPLE,
    ecolor=DARK,
    markersize=7,
    capsize=3,
    linewidth=1.2
)

ax.axvline(1.0, linestyle="--", color=DARK, linewidth=1)

ax.set_yticks(y)
ax.set_yticklabels(z["label"], fontsize=10)

ax.set_xscale("log")
ax.set_xlabel("Hazard ratio (95% CI)")
ax.set_title(
    "Angio–EMT Interface is not an independent overall-survival predictor"
)

for yi, (_, r) in zip(y, z.iterrows()):
    ax.text(
        r["CI95_high"] * 1.04,
        yi,
        f"P = {r['pvalue']:.3g}",
        va="center",
        fontsize=9
    )

fig.subplots_adjust(left=0.36, right=0.94, top=0.90, bottom=0.12)

save(fig, "Figure7", "Fig7D_adjusted_cox_forest")


# ============================================================
# FIGURE 8C
# Schoenfeld proportional-hazards tests
# ============================================================

files = [
    ("Stage-adjusted", STATS / "cox_stage_ph_test.csv"),
    ("Nodal-adjusted", STATS / "cox_nodal_ph_test.csv"),
]

rows = []

for model, f in files:
    q = pd.read_csv(f)

    print("\nPH FILE:", f)
    print("Columns:", list(q.columns))

    # Detect variable column
    variable = None
    for c in q.columns:
        n = norm(c)
        if any(x in n for x in ["variable", "covariate", "term"]):
            variable = c
            break

    if variable is None:
        variable = q.columns[0]

    # Detect PH-test p value.
    pcol = None
    for c in q.columns:
        n = norm(c)
        if n in {"p", "pvalue", "p_value"}:
            pcol = c
            break

    if pcol is None:
        for c in q.columns:
            n = norm(c)
            if "p" in n and "fdr" not in n:
                pcol = c
                break

    if pcol is None:
        raise RuntimeError(
            f"Could not identify PH-test p-value column in {f}"
        )

    for _, r in q.iterrows():
        rows.append({
            "Model": model,
            "Variable": str(r[variable]),
            "P": float(r[pcol])
        })

z = pd.DataFrame(rows)
z["Label"] = z["Model"] + ": " + z["Variable"]
z = z.sort_values("P").reset_index(drop=True)

y = np.arange(len(z))

fig, ax = plt.subplots(figsize=(8.2, 6.0))
clean_ax(ax)

ax.scatter(
    z["P"],
    y,
    s=60,
    color=BLUE,
    edgecolor="black",
    linewidth=0.4
)

ax.axvline(
    0.05,
    linestyle="--",
    linewidth=1.4,
    color=RED,
    label="P = 0.05"
)

ax.set_yticks(y)
ax.set_yticklabels(z["Label"], fontsize=10)

ax.set_xlim(0, 1)
ax.set_xlabel("Schoenfeld residual PH-test P value")
ax.set_title(
    "No evidence of proportional-hazards assumption violation"
)
ax.legend(loc="lower right")

fig.subplots_adjust(left=0.38, right=0.95, top=0.90, bottom=0.12)

save(fig, "Figure8", "Fig8C_cox_ph_assumption_qc")

print("\nFIGURE 7D AND FIGURE 8C REPAIR COMPLETE")
