#!/usr/bin/env python3
from pathlib import Path

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
master = ROOT / "src" / "paper1" / "paper1_master.py"
backup = ROOT / "src" / "paper1" / "paper1_master_before_cnv_v2_patch.py"

text = master.read_text(encoding="utf-8")
backup.write_text(text, encoding="utf-8")

start = text.index("def cnv_analysis(")
end = text.index("def methylation_analysis(", start)

replacement = '''def cnv_analysis(
    bridges,
    rna
):
    log.info(
        "Running validated CNV v2 analysis"
    )

    from cnv_analysis_updated_v2 import (
        cnv_analysis as validated_cnv_analysis
    )

    return validated_cnv_analysis(
        bridges,
        rna,
        cnv_file=CNV_FILE,
        tables_dir=TABLES,
        fdr_threshold=FDR,
        rho_threshold=0.20,
        min_paired_samples=20
    )


# ============================================================
# STAGE 8 — METHYLATION
# ============================================================

'''

new_text = text[:start] + replacement + text[end:]
master.write_text(new_text, encoding="utf-8")

print("CNV function patched successfully.")
print(f"Backup: {backup}")
print(f"Updated: {master}")
