"""
Dataset module for music auto-tagging.

Exports
-------
INSTRUMENT_TAGS  : list[str]   — 6 instrument tag names
MOOD_TAGS        : list[str]   — 10 mood/theme tag names
CROP_FRAMES      : int         — fixed time-axis crop length (30 s)
build_registry   : function    — builds unified track DataFrame from split CSVs
MusicTaggingDataset : Dataset  — PyTorch Dataset returning (spec, inst_labels, mood_labels)
get_dataloaders  : function    — convenience wrapper returning (train, val, test) DataLoaders

Usage in Colab
--------------
    import sys
    sys.path.insert(0, '/content/drive/MyDrive/Queen Mary/DL4AM/Coursework')
    from src.dataset import get_dataloaders, INSTRUMENT_TAGS, MOOD_TAGS

    BASE = '/content/drive/MyDrive/Queen Mary/DL4AM/Coursework'
    train_loader, val_loader, test_loader = get_dataloaders(
        splits_path   = f'{BASE}/data/splits',
        features_path = f'{BASE}/data/features',
        batch_size    = 32,
    )
"""

import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INSTRUMENT_TAGS = ['piano', 'synthesizer', 'guitar', 'bass', 'strings', 'drums']

MOOD_TAGS = [
    'energetic', 'dark', 'film', 'relaxing', 'love',
    'emotional', 'sad', 'happy', 'epic', 'meditative',
]

CROP_FRAMES = 1406  # 30 seconds at sr=12 000 Hz, hop_size=256


# ---------------------------------------------------------------------------
# Label encoding helpers
# ---------------------------------------------------------------------------

def encode_instrument_labels(tags_str: str) -> np.ndarray:
    """Convert a raw TAGS string to a multi-hot instrument vector (float32, len 6)."""
    tags   = [t.strip() for t in str(tags_str).split(',')]
    vector = np.zeros(len(INSTRUMENT_TAGS), dtype=np.float32)
    for i, tag in enumerate(INSTRUMENT_TAGS):
        if f'instrument---{tag}' in tags:
            vector[i] = 1.0
    return vector


def encode_mood_labels(tags_str: str) -> np.ndarray:
    """Convert a raw TAGS string to a multi-hot mood/theme vector (float32, len 10)."""
    tags   = [t.strip() for t in str(tags_str).split(',')]
    vector = np.zeros(len(MOOD_TAGS), dtype=np.float32)
    for i, tag in enumerate(MOOD_TAGS):
        if f'mood/theme---{tag}' in tags:
            vector[i] = 1.0
    return vector


# ---------------------------------------------------------------------------
# Registry builder
# ---------------------------------------------------------------------------

def build_registry(splits_path: str, features_path: str) -> pd.DataFrame:
    """
    Build a unified DataFrame of all tracks across both subsets.

    Reads every {task}_{split}.csv file from splits_path and merges them into a
    single table.  Each row represents one unique track and contains:

        track_id          str          — MTG-Jamendo track identifier
        feature_path      str          — absolute path to the .npy mel spectrogram
        instrument_labels np.ndarray   — multi-hot float32 vector, shape (6,)
        mood_labels       np.ndarray   — multi-hot float32 vector, shape (10,)
        split             str          — 'train', 'val', or 'test'

    Tracks that appear in both the instrument and mood subsets keep both label
    vectors populated.  Tracks that appear in only one subset have a zero vector
    for the other label type.

    Tracks whose .npy file is missing from features_path are silently skipped.

    Parameters
    ----------
    splits_path : str
        Directory containing instrument_train.csv, mood_val.csv, etc.
    features_path : str
        Directory containing <track_id>.npy mel spectrogram files.

    Returns
    -------
    pd.DataFrame
    """
    records: dict = {}

    for task in ('instrument', 'mood'):
        for split in ('train', 'val', 'test'):
            csv_path = os.path.join(splits_path, f'{task}_{split}.csv')
            if not os.path.exists(csv_path):
                continue

            df     = pd.read_csv(csv_path)
            id_col = df.columns[0]

            for _, row in df.iterrows():
                track_id  = str(row[id_col])
                feat_path = os.path.join(features_path, f'{track_id}.npy')

                if not os.path.exists(feat_path):
                    continue

                if track_id not in records:
                    records[track_id] = {
                        'track_id':          track_id,
                        'feature_path':      feat_path,
                        'instrument_labels': np.zeros(len(INSTRUMENT_TAGS), dtype=np.float32),
                        'mood_labels':       np.zeros(len(MOOD_TAGS),       dtype=np.float32),
                        'split':             split,
                    }

                if task == 'instrument':
                    records[track_id]['instrument_labels'] = encode_instrument_labels(row['TAGS'])
                else:
                    records[track_id]['mood_labels'] = encode_mood_labels(row['TAGS'])

    registry = pd.DataFrame.from_dict(records, orient='index').reset_index(drop=True)
    return registry


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class MusicTaggingDataset(Dataset):
    """
    PyTorch Dataset for music auto-tagging.

    Returns log-mel spectrogram crops with instrument and mood/theme labels.
    Applies a random crop along the time axis during training and a centre crop
    during validation/test.

    Parameters
    ----------
    registry_df : pd.DataFrame
        Output of build_registry().
    split : str
        One of 'train', 'val', 'test'.
    crop_frames : int
        Number of time frames per crop (default CROP_FRAMES = 1406 ≈ 30 s).

    Returns (per __getitem__)
    -------------------------
    spec              : torch.FloatTensor, shape (1, 96, crop_frames)
    instrument_labels : torch.FloatTensor, shape (6,)
    mood_labels       : torch.FloatTensor, shape (10,)
    """

    def __init__(
        self,
        registry_df: pd.DataFrame,
        split: str = 'train',
        crop_frames: int = CROP_FRAMES,
    ):
        self.data        = registry_df[registry_df['split'] == split].reset_index(drop=True)
        self.split       = split
        self.crop_frames = crop_frames

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        row  = self.data.iloc[idx]
        spec = np.load(row['feature_path'])  # (96, T)

        T = spec.shape[1]
        if self.split == 'train':
            start = np.random.randint(0, T - self.crop_frames)
        else:
            start = (T - self.crop_frames) // 2

        spec = spec[:, start:start + self.crop_frames]  # (96, crop_frames)

        spec              = torch.tensor(spec,                    dtype=torch.float32).unsqueeze(0)
        instrument_labels = torch.tensor(row['instrument_labels'], dtype=torch.float32)
        mood_labels       = torch.tensor(row['mood_labels'],       dtype=torch.float32)

        return spec, instrument_labels, mood_labels


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def get_dataloaders(
    splits_path:   str,
    features_path: str,
    batch_size:    int = 32,
    num_workers:   int = 2,
    crop_frames:   int = CROP_FRAMES,
):
    """
    Build train/val/test DataLoaders in one call.

    Parameters
    ----------
    splits_path : str
        Directory containing split CSV files.
    features_path : str
        Directory containing .npy mel spectrogram files.
    batch_size : int
        Mini-batch size (default 32).
    num_workers : int
        DataLoader worker processes (default 2; set to 0 on Windows).
    crop_frames : int
        Fixed crop length in frames (default 1406).

    Returns
    -------
    train_loader, val_loader, test_loader : DataLoader
    """
    registry = build_registry(splits_path, features_path)

    train_ds = MusicTaggingDataset(registry, split='train', crop_frames=crop_frames)
    val_ds   = MusicTaggingDataset(registry, split='val',   crop_frames=crop_frames)
    test_ds  = MusicTaggingDataset(registry, split='test',  crop_frames=crop_frames)

    shared = dict(num_workers=num_workers, pin_memory=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **shared)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **shared)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **shared)

    print(f'Registry: {len(registry)} tracks  '
          f'(train {len(train_ds)} / val {len(val_ds)} / test {len(test_ds)})')

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Overlap-only factory (multi-task model)
# ---------------------------------------------------------------------------

def get_overlap_dataloaders(
    splits_path:   str,
    features_path: str,
    batch_size:    int = 32,
    num_workers:   int = 2,
    crop_frames:   int = CROP_FRAMES,
):
    """
    Build train/val/test DataLoaders restricted to the **overlap subset** —
    tracks that carry both instrument and mood/theme labels.

    Used by the multi-task model, which needs both label types per sample
    at training time.

    Returns
    -------
    train_loader, val_loader, test_loader : DataLoader
    """
    registry = build_registry(splits_path, features_path)

    has_inst = registry['instrument_labels'].apply(lambda v: float(v.sum()) > 0)
    has_mood = registry['mood_labels']      .apply(lambda v: float(v.sum()) > 0)
    overlap  = registry[has_inst & has_mood].reset_index(drop=True)

    train_ds = MusicTaggingDataset(overlap, split='train', crop_frames=crop_frames)
    val_ds   = MusicTaggingDataset(overlap, split='val',   crop_frames=crop_frames)
    test_ds  = MusicTaggingDataset(overlap, split='test',  crop_frames=crop_frames)

    shared = dict(num_workers=num_workers, pin_memory=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **shared)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **shared)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **shared)

    print(f'Overlap registry: {len(overlap)} tracks  '
          f'(train {len(train_ds)} / val {len(val_ds)} / test {len(test_ds)})')

    return train_loader, val_loader, test_loader
