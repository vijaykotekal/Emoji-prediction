import os
import pandas as pd
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REVIEW_DIR = os.path.join(ROOT, 'Results', 'mismatches_review')
CAND_FILE = os.path.join(REVIEW_DIR, 'relabel_candidates.csv')
OUT_FILE = os.path.join(REVIEW_DIR, 'relabels.csv')


def try_open(path):
    try:
        if os.name == 'nt':
            os.startfile(path)
        else:
            # mac / linux fallback
            opener = 'open' if sys.platform == 'darwin' else 'xdg-open'
            os.system(f"{opener} '{path}'")
    except Exception as e:
        print('Could not open file:', e)


def main():
    if not os.path.exists(CAND_FILE):
        print('relabel_candidates.csv not found at', CAND_FILE)
        return
    df = pd.read_csv(CAND_FILE)
    relabels = []
    for i, row in df.iterrows():
        fn = row.get('filename')
        true = row.get('true_label')
        pred = row.get('pred_label')
        score = row.get('score', '')
        path = row.get('path')
        print('\n#{} {} (true={} pred={} score={})'.format(i, fn, true, pred, score))
        print('path:', path)
        while True:
            ans = input("New label (enter=skip, p=play, q=quit): ").strip()
            if ans == '':
                break
            if ans == 'q':
                df_out = pd.DataFrame(relabels, columns=['filename','old_label','new_label','path'])
                df_out.to_csv(OUT_FILE, index=False)
                print('Wrote', OUT_FILE)
                return
            if ans == 'p':
                try_open(path)
                continue
            # otherwise treat as new label
            relabels.append((fn, true, ans, path))
            break

    df_out = pd.DataFrame(relabels, columns=['filename','old_label','new_label','path'])
    df_out.to_csv(OUT_FILE, index=False)
    print('Wrote', OUT_FILE)


if __name__ == '__main__':
    main()
