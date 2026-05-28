import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
META = os.path.join(ROOT, 'data', 'dataset_metadata.csv')
SUG = os.path.join(ROOT, 'Results', 'mismatches_review', 'suggested_relabels.csv')
BAK = META + '.bak'


def main():
    if not os.path.exists(SUG):
        print('No suggested relabels at', SUG)
        return
    df_meta = pd.read_csv(META)
    df_sug = pd.read_csv(SUG)
    # try to locate a column containing file path
    if 'path' in df_meta.columns:
        df_meta['__fullpath'] = df_meta['path']
    elif 'relative_path' in df_meta.columns:
        df_meta['__fullpath'] = df_meta['relative_path']
    elif 'folder' in df_meta.columns and 'filename' in df_meta.columns:
        df_meta['__fullpath'] = df_meta['folder'].astype(str).str.rstrip('/') + '/' + df_meta['filename'].astype(str)
    else:
        raise RuntimeError('No known path column in metadata')
    # try to match by filename base
    df_meta['__basename'] = df_meta['__fullpath'].apply(lambda p: os.path.basename(p))
    changed = 0
    for _, r in df_sug.iterrows():
        fn = r['filename']
        new = r['new_label']
        mask = df_meta['__basename'] == fn
        if mask.sum() == 0:
            print('No match for', fn)
            continue
        df_meta.loc[mask, 'label'] = new
        changed += mask.sum()
    if changed == 0:
        print('No changes applied')
        return
    # backup and write
    os.rename(META, BAK)
    df_meta.drop(columns=['__fullpath', '__basename'], inplace=True)
    df_meta.to_csv(META, index=False)
    print('Applied', changed, 'relabels; backup written to', BAK)


if __name__ == '__main__':
    main()
