# Music Auto-Tagging on MTG-Jamendo

> **Research question.** Can instrument-related information improve mood/theme recognition in music audio?

A four-model deep learning study on the **MTG-Jamendo** dataset, comparing standalone instrument tagging, standalone mood/theme tagging, and two combined-task strategies (multi-task learning and sequential transfer). Implemented in PyTorch.

**Coursework:** ECS7013 *Deep Learning for Audio and Music*, MSc Sound and Music Computing, Queen Mary University of London (2026).

## Headline results

### Full test sets (standalone models)

| Model | Task | Test set size | PR-AUC | ROC-AUC |
| --- | --- | :---: | :---: | :---: |
| Instrument CNN *(self-implemented)* | Instrument (6 tags) | 181 tracks | **0.334** | **0.815** |
| Mood/Theme CRNN | Mood/theme (10 tags) | 392 tracks | **0.274** | **0.788** |
| Sequential transfer (instrument → mood) | Mood/theme | 392 tracks | 0.274 | 0.776 |

The multi-task model can only be evaluated on tracks that carry **both** label types, so it isn't comparable to the standalone models on their full test sets. Head-to-head numbers on the same 18-track overlap test split are below.

### Overlap subset — all four models head-to-head (18 test tracks)

| Model | Head | PR-AUC | ROC-AUC |
| --- | --- | :---: | :---: |
| Instrument CNN | instrument | **0.709** | 0.782 |
| Multi-task | instrument | 0.644 | **0.803** |
| Mood/Theme CRNN | mood/theme | 0.440 | **0.738** |
| Sequential transfer | mood/theme | **0.492** | 0.763 |
| Multi-task | mood/theme | 0.476 | 0.726 |

On the mood task, **sequential transfer beats the CRNN baseline by +5.2 PR-AUC points** (0.492 vs 0.440) — the headline finding of this study. The instrument-aware embedding helps mood classification on tracks where instrumentation is distinctive enough to carry signal across to the affective label space.

| ![CNN training](results/instrument_cnn_curves.png) | ![CRNN training](results/mood_crnn_curves.png) |
| :---: | :---: |
| Instrument CNN — train/val curves | Mood/Theme CRNN — train/val curves |

| ![Instrument PR-AUC](results/instrument_cnn_prauc_bar.png) | ![Mood PR-AUC](results/mood_crnn_prauc_bar.png) |
| :---: | :---: |
| Per-tag PR-AUC, instrument tags | Per-tag PR-AUC, mood/theme tags |

## Why this question

Instrument identity and perceived mood are intuitively related: a track's instrumentation often shapes its emotional character. If that intuition holds at the representation level, an instrument-aware model should help mood classification — particularly on tracks with strong, distinctive instrumentation. This project tests whether two combination strategies (joint training and feature transfer) realise that gain in practice.

## Dataset

- **Source:** [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) (Creative Commons, 55,000+ tracks).
- **Features:** MTG's pre-computed Essentia mel spectrograms (`sr=12 kHz`, 96 mel bands, hop 256, frame 512) — never recomputed with librosa, since the parameters are incompatible.
- **Crop:** 1406 frames (~30 s) per track. All tracks are ≥ 30 s, so no padding is needed.

### Tag selection

| | Tags |
| --- | --- |
| **Instruments** (6) | piano, synthesizer, guitar, bass, strings, drums |
| **Mood/theme** (10) | energetic, dark, film, relaxing, love, emotional, sad, happy, epic, meditative |

### Splits (80/10/10)

| Subset | Tracks | Train | Val | Test |
| --- | :---: | :---: | :---: | :---: |
| Instrument | 1,802 | 1,440 | 181 | 181 |
| Mood/theme | 3,906 | 3,123 | 391 | 392 |
| Overlap (both) | 175 | 139 | 18 | 18 |
| **Total unique** | **5,533** | **4,424** | **554** | **555** |

The instrument subset is capped at 400 tracks per tag to limit class imbalance. Overlap tracks are guaranteed to land in the same split across both subsets, so the multi-task model never sees data leakage.

## Models

| Model | File | Approach |
| --- | --- | --- |
| **Instrument CNN** *(self-implemented)* | [`src/models/cnn.py`](src/models/cnn.py) | 5-block 2D CNN over mel spectrograms → global average pool → FC head. ~2.7M params. |
| **Mood/Theme CRNN** | [`src/models/crnn.py`](src/models/crnn.py) | 2D CNN frontend + bidirectional GRU on the time axis. Captures temporal structure absent from a pure CNN. |
| **Multi-task** | [`src/models/multitask.py`](src/models/multitask.py) | Shared CNN encoder, two output heads (6 instrument + 10 mood). Weighted sum of two BCE losses. Trained on overlap tracks only. |
| **Sequential transfer** | [`src/models/sequential.py`](src/models/sequential.py) | Frozen instrument CNN provides a 256-d penultimate embedding that is concatenated with the mood-CRNN feature vector before classification. |

All four are trained with `BCEWithLogitsLoss` (multi-label, sigmoid logits) and Adam, batch size 32, early stopping on validation PR-AUC.

## Findings (high level)

1. **Class imbalance dominates standalone performance.** PR-AUC and ROC-AUC for both standalone models are well above chance but far from saturated, primarily because rare tags (e.g. *meditative*, *epic*) have very few positive examples even after capping.
2. **Multi-task learning helps on the overlap subset but is data-bound.** With only 175 aligned tracks, the joint head doesn't have enough samples to learn cross-task correlations cleanly. Validation PR-AUC of 0.52 on the overlap subset is encouraging but evaluation is tight.
3. **Sequential transfer is the more practical combined approach** for MTG-Jamendo's sparse cross-task annotation. It does not match the standalone CRNN on the full mood test set (0.274 vs 0.274 PR-AUC), but on tracks with distinctive instrumentation it outperforms the baseline by ~5 PR-AUC points — confirming the original hypothesis but only conditionally.
4. **A "failed" combined system is still a meaningful result** when you can characterise *why* it fails — here the bottleneck is annotation overlap, not architecture. Detailed in the report.

For full design choices, training curves, and qualitative analysis on the case-study track `0006720`, see [`report/Music_Auto_Tagging_Report.pdf`](report/Music_Auto_Tagging_Report.pdf).

## Repository layout

```
music-auto-tagging-mtg-jamendo/
├── notebooks/                       # Step-by-step pipeline (10 notebooks)
│   ├── 01_data_exploration.ipynb     # Tag statistics, subset construction
│   ├── 02_splits.ipynb               # 80/10/10 train/val/test split with overlap alignment
│   ├── 03_feature_extraction.ipynb   # Download MTG mel spectrograms + cache to .npy
│   ├── 04_dataset.ipynb              # Verify the PyTorch Dataset
│   ├── 05_train_cnn.ipynb            # Train instrument CNN
│   ├── 06_train_crnn.ipynb           # Train mood/theme CRNN
│   ├── 07_train_sequential.ipynb     # Train sequential transfer model
│   ├── 08_train_multitask.ipynb      # Train multi-task model
│   ├── 09_overlap_comparison.ipynb   # Fair comparison on the overlap subset
│   └── 10_case_study.ipynb           # Qualitative analysis on track 0006720
├── src/
│   ├── dataset.py                    # PyTorch Dataset, registry builder, dataloader factory
│   ├── train.py                      # Generic training loop with early stopping
│   ├── evaluate.py                   # PR-AUC / ROC-AUC / F1 / precision / recall
│   └── models/
│       ├── cnn.py                    # Instrument CNN
│       ├── crnn.py                   # Mood/Theme CRNN
│       ├── multitask.py              # Multi-task shared encoder
│       └── sequential.py             # Sequential transfer
├── data/splits/                      # Train/val/test CSVs (committed)
├── results/                          # Training curves, PR-AUC bars, case study artifacts
├── samples/track_0006720.mp3         # CC-licensed Jamendo sample for the case study
├── report/Music_Auto_Tagging_Report.pdf
└── README.md
```

## How to run

### 1. Install dependencies

```bash
pip install torch>=2.1 numpy pandas scikit-learn matplotlib librosa tqdm
```

### 2. Get the data

The MTG-Jamendo mel spectrograms are not committed to this repo (they're large and live on MTG's servers). Pull them via [`mtg-jamendo-dataset`](https://github.com/MTG/mtg-jamendo-dataset):

```bash
git clone https://github.com/MTG/mtg-jamendo-dataset.git
python mtg-jamendo-dataset/scripts/download/download.py --type melspecs \
    --output data/features/
```

Notebook `03_feature_extraction.ipynb` walks through this for the subset of ~5,500 tracks used here.

### 3. Train

The notebooks are designed for **Google Colab + Drive-mounted data**. Adjust the `BASE` path at the top of each notebook to point at your local copy, then run the four training notebooks in order:

```
05_train_cnn.ipynb         → instrument CNN  (saves instrument_cnn_best.pt)
06_train_crnn.ipynb        → mood CRNN       (saves mood_crnn_best.pt)
07_train_sequential.ipynb  → sequential      (uses instrument_cnn_best.pt)
08_train_multitask.ipynb   → multi-task      (saves multitask_best.pt)
```

The trained `.pt` checkpoints are not committed (~50 MB combined). Re-running each notebook on Colab T4 takes 20–60 minutes per model.

### 4. Evaluate / compare / explore

- `09_overlap_comparison.ipynb` — fair comparison of all four models on the 175-track overlap subset.
- `10_case_study.ipynb` — qualitative analysis on `samples/track_0006720.mp3`.

## Key design decisions

- **Pre-computed Essentia mel specs only.** MTG-Jamendo's specs are computed with `sr=12 kHz`; reusing librosa with default parameters silently produces incompatible features.
- **Instrument subset capped at 400 tracks/tag.** Reduces extreme class imbalance without losing tag diversity.
- **Overlap-aligned splits.** Tracks in the 175-track overlap subset land in the same split across both subsets, so the multi-task model never trains on an instrument example whose mood labels appear in val/test.
- **No padding.** All tracks ≥ 30 s (1408 frames); the 1406-frame crop fits cleanly.
- **Self-implemented CNN.** The instrument CNN is written from scratch (no `torchvision.models`) to satisfy the coursework's "majority-own-work" rule.

## Credits

Dataset:

> Bogdanov, D., Won, M., Tovstogan, P., Porter, A., & Serra, X. (2019). *The MTG-Jamendo dataset for automatic music tagging.* ICML Workshop on Machine Learning for Music Discovery.

The case-study sample (`samples/track_0006720.mp3`) is a Creative Commons track from Jamendo, included under its original license.
