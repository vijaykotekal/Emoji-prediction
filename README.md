# Multimodal Emotion Recognition (TESS)

This project contains pipelines for speech-only, text-only, and fusion emotion recognition using the TESS dataset.

## Structure

- `data/` - TESS audio data and `dataset_metadata.csv`
- `models/speech_pipeline/` - speech-only training and test entry points
- `models/text_pipeline/` - text-only training and test entry points
- `models/fusion_pipeline/` - multimodal fusion training and test entry points
- `Results/` - reports, confusion matrices, predictions, and mismatch review files
- `artifacts/` - trained/exported model files
- `scripts/` - utility scripts for metadata, evaluation, export, and review
- `web_backend/`, `web_frontend/` - related demo app
- `docs/` - assignment PDF and extracted text

## Quick commands

- Train the speech pipeline:

```bash
python models/speech_pipeline/train.py
python scripts/generate_predictions_and_mismatches.py
python scripts/summarize_mismatches.py
```

- Text-only pipeline:

```bash
python models/text_pipeline/train.py
```

- Fusion pipeline (late fusion baseline):

```bash
python models/fusion_pipeline/train.py
```

- Run full evaluation (speech/text/fusion):

```bash
python scripts/evaluate_all.py
```

Results are written to the `Results/` folder.
Older outputs from the previous speaker-prefixed 14-label setup are preserved in `Results/legacy_14_label/`.

See `report.md` for a short writeup.
