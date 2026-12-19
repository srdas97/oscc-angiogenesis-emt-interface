#!/usr/bin/env python3
"""
Install methylation_analysis_updated_v3.py into the Paper 1 source tree.
The master wrapper already imports methylation_analysis_updated_v2, so this
installer replaces that module with the corrected v3 implementation while
keeping the existing wrapper unchanged.
"""

from pathlib import Path
import shutil
import datetime

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")

SRC = ROOT / "methylation_analysis_updated_v3.py"
DEST = ROOT / "src" / "paper1" / "methylation_analysis_updated_v2.py"

if not SRC.exists():
    raise FileNotFoundError(
        f"Expected file not found: {SRC}"
    )

stamp = datetime.datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

backup = DEST.with_name(
    f"methylation_analysis_updated_v2_before_annotation_fix_{stamp}.py"
)

if DEST.exists():
    shutil.copy2(
        DEST,
        backup
    )

shutil.copy2(
    SRC,
    DEST
)

print("Installed corrected methylation module.")
print(f"Source:      {SRC}")
print(f"Destination: {DEST}")
print(f"Backup:      {backup}")
