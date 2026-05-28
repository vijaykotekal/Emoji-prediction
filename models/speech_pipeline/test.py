import os
import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
# find a wav file
wav_path = None
for dirpath, dirs, files in os.walk(ROOT):
    for f in files:
        if f.lower().endswith('.wav'):
            wav_path = os.path.join(dirpath, f)
            break
    if wav_path:
        break

if not wav_path:
    print('No wav file found in repo to test')
    raise SystemExit(1)

print('Using test file:', wav_path)

# test audio-only
with open(wav_path, 'rb') as fh:
    r = requests.post('http://127.0.0.1:8000/predict', files={'file': (os.path.basename(wav_path), fh, 'audio/wav')})
    print('audio-only status', r.status_code, r.text)

# test text-only
r = requests.post('http://127.0.0.1:8000/predict', data={'transcript': 'I am very happy today'})
print('text-only status', r.status_code, r.text)

# test combined
with open(wav_path, 'rb') as fh:
    r = requests.post('http://127.0.0.1:8000/predict', files={'file': (os.path.basename(wav_path), fh, 'audio/wav')}, data={'transcript':'this sounds angry'})
    print('combined status', r.status_code, r.text)
