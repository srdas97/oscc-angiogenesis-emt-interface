#!/usr/bin/env python3
"""
Patch paper1_master.py so methylation_analysis() calls the validated
methylation_analysis_updated_v2.py module.
"""

from pathlib import Path

ROOT = Path(
    "/blue/rcstudents/sr.das/oscc_project"
)

MASTER = (
    ROOT
    / "src"
    / "paper1"
    / "paper1_master.py"
)

BACKUP = (
    ROOT
    / "src"
    / "paper1"
    / "paper1_master_before_methylation_v2_patch.py"
)

text = MASTER.read_text(
    encoding="utf-8"
)

BACKUP.write_text(
    text,
    encoding="utf-8"
)

start = text.index(
    "def methylation_analysis("
)

end = text.index(
    "def integrate_multiomics(",
    start
)

replacement = """def methylation_analysis(
    scores
):
    log.info(
        "Running validated methylation v2 analysis"
    )

    from methylation_analysis_updated_v2 import (
        methylation_analysis as validated_methylation_analysis
    )

    return validated_methylation_analysis(
        scores,
        meth_file=METH_FILE,
        annotation_file=ANNOT_FILE,
        tables_dir=TABLES,
        chunk_size=5000,
        min_coverage_fraction=0.20,
        min_matched_patients=20,
        fdr_threshold=FDR,
        effect_size_threshold=0.20,
        discovery_p_threshold=1e-4
    )


# ============================================================
# MULTIOMICS INTEGRATION
# ============================================================

"""

new_text = (
    text[
        :start
    ]
    +
    replacement
    +
    text[
        end:
    ]
)

MASTER.write_text(
    new_text,
    encoding="utf-8"
)

print(
    "Methylation function patched successfully."
)

print(
    f"Backup: {BACKUP}"
)

print(
    f"Updated: {MASTER}"
)
