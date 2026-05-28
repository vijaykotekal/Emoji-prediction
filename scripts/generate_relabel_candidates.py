import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MISMATCHES = os.path.join(ROOT, 'Results', 'mismatches.csv')
OUT_DIR = os.path.join(ROOT, 'Results', 'mismatches_review')
OUT_FILE = os.path.join(OUT_DIR, 'relabel_candidates.csv')


def find_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main(top_n=500):
    if not os.path.exists(MISMATCHES):
        print('mismatches.csv not found at', MISMATCHES)
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(MISMATCHES)

    # heuristics for common column names
    fn_col = find_column(df, ['filename', 'file', 'wav', 'path'])
    true_col = find_column(df, ['true_label', 'true', 'label', 'target'])
    pred_col = find_column(df, ['predicted', 'pred', 'pred_label', 'prediction'])
    score_col = find_column(df, ['score', 'confidence', 'prob', 'probability'])

    if fn_col is None or true_col is None or pred_col is None:
        print('Could not find expected columns in mismatches.csv. Columns found:', list(df.columns))
        return

    out = pd.DataFrame()
    out['filename'] = df[fn_col]
    out['true_label'] = df[true_col]
    out['pred_label'] = df[pred_col]
    if score_col is not None:
        out['score'] = df[score_col]
    else:
        out['score'] = 0.0

    # try to resolve a full path for each file
    def resolve_path(fn):
        if os.path.isabs(fn) and os.path.exists(fn):
            return fn
        # check mismatches_review
        cand = os.path.join(OUT_DIR, fn)
        if os.path.exists(cand):
            return cand
        # check TESS data dir
        tess_dir = os.path.join(ROOT, 'data', 'TESS Toronto emotional speech set data')
        if os.path.exists(tess_dir):
            for root, _, files in os.walk(tess_dir):
                if os.path.basename(fn) in files:
                    return os.path.join(root, os.path.basename(fn))
        # fallback: return filename as-is
        return fn

    out['path'] = out['filename'].apply(resolve_path)

    # sort by descending confidence (if available)
    out = out.sort_values(by='score', ascending=False)
    out = out.head(top_n)
    out.to_csv(OUT_FILE, index=False)
    print('Wrote', OUT_FILE, 'rows=', len(out))


if __name__ == '__main__':
    main()
