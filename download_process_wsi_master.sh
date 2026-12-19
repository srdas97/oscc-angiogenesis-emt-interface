#!/bin/bash
set -e

PROJECT="/blue/rcstudents/sr.das/oscc_project"
GDC_DIR="$PROJECT/gdc_download"
WSI_DIR="$PROJECT/wsi"
MANIFEST="$GDC_DIR/gdc_manifest.txt"

mkdir -p "$GDC_DIR"
mkdir -p "$WSI_DIR"
cd "$GDC_DIR"

echo "===== WSI MASTER DOWNLOAD START ====="

if [ ! -f "$MANIFEST" ]; then
    echo "ERROR: Manifest not found:"
    echo "$MANIFEST"
    echo ""
    echo "Download a GDC manifest from portal.gdc.cancer.gov and save it as:"
    echo "$MANIFEST"
    exit 1
fi

echo "===== Checking gdc-client ====="

if command -v gdc-client >/dev/null 2>&1; then
    GDC_CLIENT="gdc-client"
else
    echo "gdc-client not found in PATH."
    echo "Downloading GDC Data Transfer Tool v2.0.0..."

    ZIP="gdc-client_2.0.0_Ubuntu_x64-py3.8-ubuntu-20.04.zip"

    if [ ! -f "$ZIP" ]; then
        wget -O "$ZIP" "https://gdc.cancer.gov/system/files/public/file/gdc-client_2.0.0_Ubuntu_x64-py3.8-ubuntu-20.04.zip"
    fi

    unzip -o "$ZIP" -d gdc-client-tool

    GDC_CLIENT=$(find "$GDC_DIR/gdc-client-tool" -type f -name "gdc-client" | head -n 1)

    if [ -z "$GDC_CLIENT" ]; then
        echo "ERROR: Could not find gdc-client after unzip."
        exit 1
    fi

    chmod +x "$GDC_CLIENT"
fi

echo "Using gdc-client:"
echo "$GDC_CLIENT"

echo "===== Downloading WSI files from manifest ====="

"$GDC_CLIENT" download -m "$MANIFEST" -d "$GDC_DIR/downloaded_slides"

echo "===== Copying slide images to wsi/ ====="

find "$GDC_DIR/downloaded_slides" \
    \( -name "*.svs" -o -name "*.tif" -o -name "*.tiff" -o -name "*.ndpi" -o -name "*.mrxs" \) \
    -exec cp -n {} "$WSI_DIR/" \;

echo "===== WSI files copied ====="
find "$WSI_DIR" -maxdepth 1 -type f | wc -l

echo "===== Creating WSI manifest table ====="

python - <<'PY'
from pathlib import Path
import pandas as pd

PROJECT = Path("/blue/rcstudents/sr.das/oscc_project")
WSI_DIR = PROJECT / "wsi"
OUT = PROJECT / "results" / "wsi_download_inventory"
OUT.mkdir(parents=True, exist_ok=True)

exts = [".svs", ".tif", ".tiff", ".ndpi", ".mrxs"]
rows = []

for p in sorted(WSI_DIR.iterdir()):
    if p.suffix.lower() in exts:
        rows.append({
            "file_name": p.name,
            "file_path": str(p),
            "patient12": p.stem[:12],
            "sample16": p.stem[:16],
            "extension": p.suffix.lower(),
            "size_GB": round(p.stat().st_size / 1024**3, 3)
        })

df = pd.DataFrame(rows)
df.to_csv(OUT / "wsi_download_inventory.csv", index=False)

print(df.head())
print("Total WSI:", len(df))
print("Saved:", OUT / "wsi_download_inventory.csv")
PY

echo "===== Running Layers 21–30 ====="

cd "$PROJECT"
python master_layer_21_30_clean.py

echo "===== DONE ====="
