import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CAND = os.path.join(ROOT, 'Results', 'mismatches_review', 'relabel_candidates.csv')
OUT = os.path.join(ROOT, 'Results', 'mismatches_review', 'suggested_relabels.csv')

THRESH = float(os.environ.get('SUGGEST_THRESHOLD', '0.9'))


def main(thresh=THRESH):
    if not os.path.exists(CAND):
        print('relabel_candidates.csv not found at', CAND)
        return
    df = pd.read_csv(CAND)
    if 'score' not in df.columns:
        print('No score column present; cannot auto-suggest')
        return
    # keep only rows with numeric score
    df = df[pd.to_numeric(df['score'], errors='coerce').notnull()]
    df['score'] = pd.to_numeric(df['score'])
    sug = df[df['score'] >= thresh].copy()
    if sug.empty:
        print('No suggested relabels at threshold', thresh)
        return
    sug_out = pd.DataFrame()
    sug_out['filename'] = sug['filename']
    sug_out['old_label'] = sug['true_label']
    sug_out['new_label'] = sug['pred_label']
    sug_out['path'] = sug['path']
    sug_out['score'] = sug['score']
    sug_out['reason'] = f'pred_conf>={thresh}'
    sug_out.to_csv(OUT, index=False)
    print('Wrote', OUT, 'rows=', len(sug_out))


if __name__ == '__main__':
    main()
