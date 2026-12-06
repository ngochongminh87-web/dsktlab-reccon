import re
from collections import Counter
from pathlib import Path

folder = Path("data/raw/RECCON/data/original_annotation")
counts = Counter()
for f in folder.glob("dailydialog_*.json"):
    counts.update(re.findall(r'"emotion":\s*"([^"]*)"', f.read_text(encoding="utf-8")))

for label, n in counts.most_common():
    print(f"{n:6} {label!r}")