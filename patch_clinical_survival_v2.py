#!/usr/bin/env python3
from pathlib import Path
from datetime import datetime
import shutil

ROOT = Path("/blue/rcstudents/sr.das/oscc_project")
src = ROOT / "src" / "paper1" / "clinical_survival_analysis_v1.py"
dst = ROOT / "src" / "paper1" / "clinical_survival_analysis_v2.py"

if not src.exists():
    raise FileNotFoundError(f"Missing source script: {src}")

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup = src.with_name(f"clinical_survival_analysis_v1_backup_{stamp}.py")
shutil.copy2(src, backup)

text = src.read_text(encoding="utf-8")

old = '''    for c in [
        "Age_years",
        "Male",
        "Stage_advanced",
        "HPV_positive"
    ]:
'''
new = '''    for c in [
        "Age_years",
        "Male",
        "Stage_advanced"
    ]:
'''
if old not in text:
    raise RuntimeError("Could not find stage-adjusted covariate block.")
text = text.replace(old, new, 1)

old = '''    for c in [
        "Age_years",
        "Male",
        "N_positive",
        "HPV_positive"
    ]:
'''
new = '''    for c in [
        "Age_years",
        "Male",
        "N_positive"
    ]:
'''
if old not in text:
    raise RuntimeError("Could not find nodal-adjusted covariate block.")
text = text.replace(old, new, 1)

old = '''        for c in [
            "Age_years",
            "Male",
            "Stage_advanced",
            "HPV_positive"
        ]:
'''
new = '''        for c in [
            "Age_years",
            "Male",
            "Stage_advanced"
        ]:
'''
if old not in text:
    raise RuntimeError("Could not find candidate-gene adjusted covariate block.")
text = text.replace(old, new, 1)

text = text.replace(
    'labels=[\n                    "Stage I–II",\n                    "Stage III–IV"\n                ],',
    'tick_labels=[\n                    "Stage I–II",\n                    "Stage III–IV"\n                ],'
)
text = text.replace(
    'labels=[\n                    "N0",\n                    "N+"\n                ],',
    'tick_labels=[\n                    "N0",\n                    "N+"\n                ],'
)

needle = '''    # Interface Cox
    cox = run_interface_cox(
        merged
    )
'''
replacement = '''    # Interface Cox
    if "HPV_positive" in merged.columns:
        hpv_n = int(merged["HPV_positive"].notna().sum())
        log.info(
            "HPV usable N=%d; HPV is retained for descriptive/subgroup analysis "
            "but excluded from the primary multivariable Cox models to avoid "
            "complete-case collapse and unstable separation.",
            hpv_n
        )

    cox = run_interface_cox(
        merged
    )
'''
if needle not in text:
    raise RuntimeError("Could not find Interface Cox block.")
text = text.replace(needle, replacement, 1)

text = text.replace(
    "OSCC Paper 1 — Clinical and survival analysis v1",
    "OSCC Paper 1 — Clinical and survival analysis v2"
)

dst.write_text(text, encoding="utf-8")
compile(text, str(dst), "exec")

print(f"Backup created: {backup}")
print(f"Created: {dst}")
print("Syntax check: PASSED")
print("Primary multivariable Cox now excludes sparse HPV.")
