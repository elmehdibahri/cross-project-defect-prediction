"""Unpack the three original datasets into data/raw/.

Run once from the repository root:

    python scripts/setup_data.py

It extracts data/raw/_zips/*.zip into data/raw/ and never overwrites an
existing file (so data/raw/README.md is kept).
"""
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
ZIPS = os.path.join(RAW, "_zips")

for name in sorted(os.listdir(ZIPS)):
    if not name.endswith(".zip"):
        continue
    added = skipped = 0
    with zipfile.ZipFile(os.path.join(ZIPS, name)) as z:
        for member in z.infolist():
            target = os.path.realpath(os.path.join(RAW, member.filename))
            if not target.startswith(os.path.realpath(RAW) + os.sep):
                raise ValueError(f"unsafe path in {name}: {member.filename}")
            if member.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            if os.path.exists(target):
                skipped += 1
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            added += 1
    print(f"{name}: {added} files extracted, {skipped} already present")

print("Done. Data is in", RAW)
