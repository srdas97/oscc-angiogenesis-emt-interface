import importlib
import sys

required = [
    "pandas",
    "numpy",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn"
]

missing = []

for pkg in required:
    try:
        importlib.import_module(pkg)
    except ImportError:
        missing.append(pkg)

if missing:
    print("❌ Missing packages:")
    for m in missing:
        print("  -", m)
    sys.exit(1)

print("✅ Environment OK")
