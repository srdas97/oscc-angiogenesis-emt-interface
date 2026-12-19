#!/usr/bin/env python3
"""
Patch paper1_master.py so integrate_multiomics() calls the validated
multiomics_analysis_updated_v2.py module.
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
    / "paper1_master_before_multiomics_v2_patch.py"
)

text = MASTER.read_text(
    encoding="utf-8"
)

BACKUP.write_text(
    text,
    encoding="utf-8"
)

start = text.index(
    "def integrate_multiomics("
)

end = text.index(
    "def bootstrap(",
    start
)

replacement = """def integrate_multiomics(
    bridges,
    mirna,
    cnv,
    methylation
):
    log.info(
        "Running validated multiomics v2 integration"
    )

    from multiomics_analysis_updated_v2 import (
        integrate_multiomics as validated_multiomics_integration
    )

    return validated_multiomics_integration(
        bridges,
        mirna,
        cnv,
        methylation,
        tables_dir=TABLES
    )


# ============================================================
# STAGE 10 — BOOTSTRAP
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
    "Multiomics function patched successfully."
)

print(
    f"Backup: {BACKUP}"
)

print(
    f"Updated: {MASTER}"
)
