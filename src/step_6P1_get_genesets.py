#!/usr/bin/env python3
from pathlib import Path
import urllib.request

OUTDIR = Path("data_raw/genesets")
OUTDIR.mkdir(parents=True, exist_ok=True)

GENESET_URLS = {
    "h.all.v2023.1.Hs.symbols.gmt":
        "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2023.1.Hs/h.all.v2023.1.Hs.symbols.gmt",

    "c2.cp.reactome.v2023.1.Hs.symbols.gmt":
        "https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2023.1.Hs/c2.cp.reactome.v2023.1.Hs.symbols.gmt"
}

def main():
    for fname, url in GENESET_URLS.items():
        out = OUTDIR / fname
        if not out.exists():
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(url, out)
            print("Saved:", out)
        else:
            print(f"{fname} already exists.")

if __name__ == "__main__":
    main()
