#!/usr/bin/env python3
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

PROJECT_ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
TABLES = PROJECT_ROOT / "tables" / "paper1_nature"
FIGURES = PROJECT_ROOT / "figures" / "paper1_nature"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

log = logging.getLogger("paper1_mirna")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

def bh(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.size == 0:
        return np.array([], dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("bh() requires finite p-values only.")
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    adjusted_ranked = ranked * n / np.arange(1, n + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted_ranked = np.clip(adjusted_ranked, 0.0, 1.0)
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_ranked
    return adjusted

def publication_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

def mirna_analysis(mirna_file, scores):
    log.info("=" * 70)
    log.info("miRNA ANALYSIS")
    log.info("=" * 70)

    MIN_MIRNA_SAMPLES = 20
    mirna_file = Path(mirna_file)

    if not mirna_file.exists():
        log.warning("miRNA file does not exist: %s", mirna_file)
        return None

    mir = pd.read_csv(mirna_file, index_col=0)
    log.info("Raw miRNA matrix shape: %d x %d", mir.shape[0], mir.shape[1])

    def tcga_patient_id(x):
        x = str(x).strip().replace(".", "-").upper()
        parts = x.split("-")
        if len(parts) >= 3 and parts[0] == "TCGA":
            return "-".join(parts[:3])
        return x

    def looks_like_tcga(x):
        return str(x).replace(".", "-").upper().startswith("TCGA-")

    n_tcga_columns = sum(looks_like_tcga(x) for x in mir.columns)
    n_tcga_rows = sum(looks_like_tcga(x) for x in mir.index)

    if n_tcga_rows > n_tcga_columns:
        log.info("miRNA samples detected in rows; transposing matrix")
        mir = mir.T

    mir = mir.apply(pd.to_numeric, errors="coerce")

    mir_patient = {}
    for col in mir.columns:
        patient = tcga_patient_id(col)
        if patient not in mir_patient:
            mir_patient[patient] = col

    if scores is None or scores.empty:
        log.warning("Program-score dataframe is empty")
        return None

    if "Interface_score" not in scores.columns:
        log.warning("Interface_score not found in program-score dataframe")
        return None

    score_patient = {}
    for idx in scores.index:
        patient = tcga_patient_id(idx)
        if patient not in score_patient:
            score_patient[patient] = idx

    common = sorted(set(mir_patient) & set(score_patient))
    log.info("Matched miRNA-score patients: %d", len(common))

    if len(common) < MIN_MIRNA_SAMPLES:
        log.warning("Too few matched miRNA patients: %d", len(common))
        return None

    mcols = [mir_patient[x] for x in common]
    srows = [score_patient[x] for x in common]

    interface = pd.to_numeric(
        scores.loc[srows, "Interface_score"],
        errors="coerce"
    ).to_numpy(dtype=float)

    coverage = mir.loc[:, mcols].notna().sum(axis=1)

    coverage_table = pd.DataFrame({
        "miRNA": coverage.index,
        "N_nonmissing": coverage.values,
        "Fraction_nonmissing": coverage.values / len(common)
    }).sort_values("N_nonmissing", ascending=False)

    coverage_table.to_csv(TABLES / "mirna_coverage_qc.csv", index=False)

    rows = []

    for mi in mir.index:
        x = pd.to_numeric(
            mir.loc[mi, mcols],
            errors="coerce"
        ).to_numpy(dtype=float)

        valid = np.isfinite(x) & np.isfinite(interface)
        n_valid = int(valid.sum())

        rho = np.nan
        p = np.nan
        status = "not_tested"

        if n_valid < MIN_MIRNA_SAMPLES:
            status = "insufficient_samples"
        else:
            xv = x[valid]
            yv = interface[valid]

            if np.unique(xv).size < 2 or np.unique(yv).size < 2:
                status = "constant_vector"
            else:
                try:
                    rho, p = spearmanr(xv, yv)
                    rho = float(rho)
                    p = float(p)

                    if np.isfinite(rho) and np.isfinite(p):
                        status = "tested"
                    else:
                        rho = np.nan
                        p = np.nan
                        status = "invalid_result"
                except Exception as e:
                    log.warning("Spearman failed for %s (N=%d): %s", mi, n_valid, e)
                    status = "spearman_error"

        rows.append({
            "miRNA": mi,
            "N": n_valid,
            "Coverage_fraction": n_valid / len(common),
            "Interface_rho": rho,
            "pvalue": p,
            "Status": status
        })

    out = pd.DataFrame(rows)
    out["FDR"] = np.nan

    valid_p = out["pvalue"].notna() & np.isfinite(out["pvalue"])
    if valid_p.sum() > 0:
        out.loc[valid_p, "FDR"] = bh(
            out.loc[valid_p, "pvalue"].to_numpy(dtype=float)
        )

    out["Significant_FDR05"] = out["FDR"] < 0.05
    out["Moderate_effect"] = out["Interface_rho"].abs() >= 0.20
    out["High_confidence"] = (
        out["Significant_FDR05"] & out["Moderate_effect"]
    )

    out["Direction"] = np.where(
        out["Interface_rho"] > 0,
        "Positive",
        np.where(out["Interface_rho"] < 0, "Negative", "Undefined")
    )

    out = out.sort_values(
        by=["FDR", "pvalue", "Interface_rho"],
        ascending=[True, True, False],
        na_position="last"
    ).reset_index(drop=True)

    out.to_csv(TABLES / "mirna_interface_correlations.csv", index=False)

    tested = out.loc[out["Status"] == "tested"].copy()
    tested.to_csv(
        TABLES / "mirna_interface_correlations_tested.csv",
        index=False
    )

    sig = out.loc[out["Significant_FDR05"]].copy()
    sig.to_csv(
        TABLES / "mirna_interface_correlations_FDR05.csv",
        index=False
    )

    high = out.loc[out["High_confidence"]].copy()
    high.to_csv(
        TABLES / "mirna_interface_high_confidence.csv",
        index=False
    )

    log.info("Total miRNAs: %d", len(out))
    log.info("miRNAs tested: %d", len(tested))
    log.info("FDR < 0.05 miRNAs: %d", len(sig))
    log.info(
        "High-confidence miRNAs (FDR<0.05 and |rho|>=0.20): %d",
        len(high)
    )

    plot_df = tested.dropna(
        subset=["Interface_rho", "FDR"]
    ).copy()

    if not plot_df.empty:
        publication_style()
        plot_df["minus_log10_FDR"] = -np.log10(
            plot_df["FDR"].clip(lower=1e-300)
        )

        fig, ax = plt.subplots(figsize=(6.2, 5.0))
        ax.scatter(
            plot_df["Interface_rho"],
            plot_df["minus_log10_FDR"],
            s=18,
            alpha=0.60,
            edgecolors="none"
        )
        ax.axvline(0, linewidth=0.8, linestyle="--")
        ax.axvline(0.20, linewidth=0.8, linestyle=":")
        ax.axvline(-0.20, linewidth=0.8, linestyle=":")
        ax.axhline(-np.log10(0.05), linewidth=0.8, linestyle="--")
        ax.set_xlabel("Spearman rho with Angio-EMT Interface")
        ax.set_ylabel("-log10(FDR)")
        ax.set_title("miRNA regulation of the Angio-EMT interface")

        fig.tight_layout()
        fig.savefig(
            FIGURES / "mirna_interface_correlations.png",
            dpi=300,
            bbox_inches="tight"
        )
        fig.savefig(
            FIGURES / "mirna_interface_correlations.pdf",
            bbox_inches="tight"
        )
        plt.close(fig)

    log.info("miRNA analysis complete")
    return out

if __name__ == "__main__":
    mirna_file = (
        PROJECT_ROOT
        / "data_processed_new"
        / "tcga_mirna_oscc.csv"
    )

    scores_file = (
        PROJECT_ROOT
        / "tables"
        / "paper1_nature"
        / "program_scores.csv"
    )

    if not scores_file.exists():
        raise FileNotFoundError(
            f"Program score file not found: {scores_file}"
        )

    scores = pd.read_csv(scores_file, index_col=0)
    result = mirna_analysis(mirna_file, scores)

    if result is not None:
        print("miRNA analysis finished successfully.")
        print(f"Results written to: {TABLES}")
        print(f"Figures written to: {FIGURES}")
        print(f"Total result rows: {len(result)}")
