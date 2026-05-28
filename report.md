# Report (Draft)

## Architecture Decisions

- Speech pipeline: log-mel spectrogram frontend (64 mel bins) -> small CNN (3 conv layers) -> adaptive pooling -> FC classifier. Rationale: lightweight and effective on short emotional utterances.

- Text pipeline: TF-IDF features + LogisticRegression baseline. Rationale: transcripts may be short; TF-IDF + linear classifier is fast and provides a strong baseline. Optionally fine-tune BERT for better performance.

- Fusion: Late fusion baseline: concatenate speech embedding and text TF-IDF features, train classifier. Rationale: simple strongest baseline; cross-attention models can be added later.

## Experiments

- Run speech-only, text-only, and fusion pipelines and compare classification reports in `Results/`.
- Current metadata uses seven canonical emotion labels. Previous 14-label speaker-prefixed outputs are preserved under `Results/legacy_14_label/` for reference.

## Error analysis

- Use `Results/mismatches.csv` and `Results/mismatches_review/` to pick 3-5 failure cases and inspect audio and transcripts.

## Visualizations

- Confusion matrices are saved in `Results/`.
- For embedding visualizations, run a t-SNE on speech encoder outputs and save plots (todo).


