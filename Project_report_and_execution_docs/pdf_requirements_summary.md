# Speech Analytics PDF - Requirements Summary

## Project Objective

Build a multimodal emotion recognition system using the TESS dataset. The system must support three variants:

- Speech-only emotion recognition
- Text-only emotion recognition
- Multimodal speech + text emotion recognition

## Required Functional Blocks

- Preprocessing: normalize speech length/quality, sampling rate, silence handling; clean and tokenize text.
- Feature extraction: derive speech emotion cues over time and text cues over tokens.
- Temporal/contextual modeling: learn speech patterns across time and text meaning across token context.
- Fusion: combine speech and text representations into one unified emotion representation.
- Classifier: predict the final emotion label from learned representations.

## Required Deliverables

- Code under `project/` with `models/speech_pipeline`, `models/text_pipeline`, `models/fusion_pipeline`, `Results`, `README.md`, and `requirements.txt`.
- Report covering architecture decisions, experiments for all three variants, comparative analysis, error analysis, and visualization of learned representation separability.
- Public repository with scripts, setup instructions, report, and results.

## Current Repository Mapping

- `models/speech_pipeline/train.py`: speech-only CNN over log-mel features.
- `models/text_pipeline/train.py`: TF-IDF + LogisticRegression text baseline.
- `models/fusion_pipeline/train.py`: late-fusion classifier using speech embeddings and text TF-IDF features.
- `data/`: TESS data and generated metadata.
- `Results/`: classification reports, confusion matrices, prediction CSVs, and mismatch review data.
- `artifacts/`: trained and exported model artifacts.
- `web_backend/` and `web_frontend/`: related demo app for prediction and review.
