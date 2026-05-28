import os
import pandas as pd
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MM_CSV = os.path.join(ROOT, 'Results', 'mismatches.csv')
OUT_DIR = os.path.join(ROOT, 'Results', 'mismatches_review')

if not os.path.exists(MM_CSV):
    print('mismatches.csv not found at', MM_CSV)
    raise SystemExit(1)

os.makedirs(OUT_DIR, exist_ok=True)
df = pd.read_csv(MM_CSV)
print('Total mismatches:', len(df))

for i,row in df.head(50).iterrows():
    src = row['path']
    if not os.path.exists(src):
        print('Missing file:', src)
        continue
    dst = os.path.join(OUT_DIR, os.path.basename(src))
    shutil.copy2(src, dst)
    print('Copied', src, '->', dst)

print('Prepared top mismatches in', OUT_DIR)
