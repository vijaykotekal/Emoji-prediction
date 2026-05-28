import os
import csv
import wave
import contextlib

try:
    import soundfile as sf
except Exception:
    sf = None

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATASET_DIR = os.path.join(ROOT, 'data', 'TESS Toronto emotional speech set data')
OUT_FILE = os.path.join(ROOT, 'data', 'dataset_metadata.csv')
TMP_FILE = OUT_FILE + '.tmp'

fields = ['relative_path','folder','filename','label','duration_sec','sample_rate','channels','sampwidth_bytes','nframes','filesize_bytes']

def emotion_label(folder):
    label = folder.lower()
    for prefix in ('oaf_', 'yaf_'):
        if label.startswith(prefix):
            label = label[len(prefix):]
    if label == 'pleasant_surprised':
        return 'pleasant_surprise'
    return label

with open(TMP_FILE, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fields)
    writer.writeheader()

    for root, dirs, files in os.walk(DATASET_DIR):
        for f in files:
            if not f.lower().endswith('.wav'):
                continue
            full = os.path.join(root, f)
            rel = os.path.relpath(full, ROOT)
            folder = os.path.basename(root)
            label = emotion_label(folder)
            try:
                if sf is not None:
                    info = sf.info(full)
                    nframes = int(info.frames)
                    fr = int(info.samplerate)
                    ch = int(info.channels)
                    sampw = 2 if '16' in str(info.subtype) else 0
                    duration = float(info.duration)
                else:
                    with contextlib.closing(wave.open(full, 'rb')) as wf:
                        nframes = wf.getnframes()
                        fr = wf.getframerate()
                        ch = wf.getnchannels()
                        sampw = wf.getsampwidth()
                        duration = nframes / float(fr) if fr else 0.0
            except (wave.Error, RuntimeError) as e:
                print(f"ERROR reading {full}: {e}")
                nframes = fr = ch = sampw = 0
                duration = 0.0
            try:
                fsize = os.path.getsize(full)
            except OSError:
                fsize = 0

            writer.writerow({
                'relative_path': rel.replace('\\', '/'),
                'folder': folder,
                'filename': f,
                'label': label,
                'duration_sec': round(duration, 4),
                'sample_rate': fr,
                'channels': ch,
                'sampwidth_bytes': sampw,
                'nframes': nframes,
                'filesize_bytes': fsize,
            })

os.replace(TMP_FILE, OUT_FILE)
print('Wrote', OUT_FILE)
