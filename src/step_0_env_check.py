#!/usr/bin/env python3
"""
Step 0 — Environment & Access
Run this first on Ubuntu / HiPerGator.
"""

import sys
import platform
import importlib

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "sklearn",
    "torch",
    "networkx",
    "matplotlib"
]

def check_python():
    if sys.version_info < (3, 9):
        raise RuntimeError("Python >= 3.9 is required")
    print(f"Python OK: {sys.version}")

def check_packages():
    print("Checking packages:")
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"  ✓ {pkg}")
        except ImportError:
            raise RuntimeError(f"Missing package: {pkg}")

def check_gpu():
    import torch
    print(f"PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        print("GPU available ✓")
        print("GPU name:", torch.cuda.get_device_name(0))
    else:
        print("⚠️  GPU not available (CPU only)")

def main():
    print("=== STEP 0: ENVIRONMENT CHECK ===")
    print("OS:", platform.platform())
    check_python()
    check_packages()
    check_gpu()
    print("Step 0 complete.")

if __name__ == "__main__":
    main()
