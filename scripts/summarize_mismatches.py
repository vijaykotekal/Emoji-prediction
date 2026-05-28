import pandas as pd
from collections import Counter
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
mm_path = os.path.join(ROOT, 'Results', 'mismatches.csv')
if not os.path.exists(mm_path):
    legacy_path = os.path.join(ROOT, 'Results', 'legacy_14_label', 'mismatches.csv')
    if os.path.exists(legacy_path):
        print('No current mismatches.csv found; summarizing legacy 14-label output.')
        mm_path = legacy_path
    else:
        print('No mismatches.csv found at', mm_path)
        raise SystemExit(0)
mm = pd.read_csv(mm_path)
print('total mismatches:', len(mm))
print('\nTop true->predicted pairs:')
for (t,p), n in Counter(zip(mm['true_label'], mm['predicted'])).most_common(15):
    print(f'{t:16s} -> {p:20s}  {n}')

print('\nMost confident wrong predictions:')
mm2 = mm.sort_values('score', ascending=False).head(20)
for _, r in mm2.iterrows():
    print(f"{r['score']:.3f}  {r['true_label']:16s} -> {r['predicted']:20s}  {r['filename']}")
