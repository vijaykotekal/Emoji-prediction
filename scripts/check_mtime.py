import os, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
files=[
    os.path.join('artifacts', 'model.pt'),
    os.path.join('notebooks', 'kaggle_train_notebook.ipynb'),
]
for f in files:
    p=os.path.join(ROOT,f)
    if os.path.exists(p):
        print(f, 'exists mtime=', time.ctime(os.path.getmtime(p)))
    else:
        print(f, 'missing')
