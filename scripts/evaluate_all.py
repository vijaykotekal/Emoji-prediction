import os
import subprocess

ROOT = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
RESULTS = os.path.join(ROOT, 'Results')
os.makedirs(RESULTS, exist_ok=True)

def run(cmd):
    print('RUN:', cmd)
    subprocess.check_call(cmd, shell=True, cwd=ROOT)

def main():
    # Run speech evaluation (existing scripts)
    run('python scripts/generate_predictions_and_mismatches.py')
    run('python scripts/summarize_mismatches.py')

    # Run text pipeline
    run('python models/text_pipeline/train.py')

    # Run fusion pipeline
    run('python models/fusion_pipeline/train.py')

    print('Evaluation complete. Results in', RESULTS)

if __name__ == '__main__':
    main()
