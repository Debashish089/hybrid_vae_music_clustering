\
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio_features import load_audio, mfcc_features, melspec_features, pool_time
from .lyrics_features import LyricsTfidfEmbedder, clean_lyrics, detect_language

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

@dataclass
class Item:
    audio_path: Optional[str]
    lyrics: Optional[str]
    label: Optional[str] = None
    language: Optional[str] = None

class AudioLyricsDataset(Dataset):
    def __init__(
        self,
        items: List[Item],
        feature_mode: str = "mfcc",   # mfcc | melspec | lyrics | hybrid
        sr: int = 22050,
        duration: float = 30.0,
        pool: str = "meanstd",
        lyrics_embedder: Optional[LyricsTfidfEmbedder] = None,
    ):
        self.items = items
        self.feature_mode = feature_mode
        self.sr = sr
        self.duration = duration
        self.pool = pool
        self.lyrics_embedder = lyrics_embedder

        if self.feature_mode in ("hybrid", "lyrics"):
            texts = [it.lyrics for it in items if it.lyrics]
            if self.lyrics_embedder is None:
                self.lyrics_embedder = LyricsTfidfEmbedder()
            if texts:
                self.lyrics_embedder.fit(texts)

    def __len__(self):
        return len(self.items)

    def _audio_vec(self, audio_path: str) -> np.ndarray:
        y, sr = load_audio(audio_path, sr=self.sr, duration=self.duration)
        if y is None:
            raise RuntimeError("Bad audio file")

        if self.feature_mode in ("melspec", "hybrid"):
            feat = melspec_features(y, sr)
        else:
            feat = mfcc_features(y, sr)
        return pool_time(feat, kind=self.pool)

    def _lyrics_vec(self, lyrics: str) -> np.ndarray:
        assert self.lyrics_embedder is not None
        return self.lyrics_embedder.transform([lyrics])[0]

    def __getitem__(self, idx: int):
        it = self.items[idx]
        parts = []

        # AUDIO FEATURES
        if self.feature_mode in ("mfcc", "melspec", "hybrid") and it.audio_path:
            try:
                parts.append(self._audio_vec(it.audio_path))
            except RuntimeError:
                return self.__getitem__((idx + 1) % len(self.items))

        # LYRICS FEATURES
        if self.feature_mode in ("lyrics", "hybrid") and it.lyrics:
            parts.append(self._lyrics_vec(it.lyrics))

        if not parts:
            raise ValueError("No usable modalities for selected feature_mode.")

        x = np.concatenate(parts).astype(np.float32)
        label = it.label if it.label is not None else "unknown"
        return {
            "x": torch.from_numpy(x),
            "label": label
        }


def scan_gtzan(root: str) -> List[Item]:
    rootp = Path(root)
    items: List[Item] = []
    for genre_dir in (rootp / "genres").glob("*"):
        if not genre_dir.is_dir():
            continue
        label = genre_dir.name
        for p in genre_dir.rglob("*"):
            if p.suffix.lower() in AUDIO_EXTS:
                items.append(Item(audio_path=str(p), lyrics=None, label=label, language=None))
    return items

def scan_gtzan_lyrics_only(lyrics_root: str) -> List[Item]:
    """
    Lyrics-only dataset derived from GTZAN songs.
    Lyrics are generated from audio using Whisper.
    """
    root = Path(lyrics_root)
    items: List[Item] = []

    for genre_dir in root.iterdir():
        if not genre_dir.is_dir():
            continue

        label = genre_dir.name  # genre label
        for txt in genre_dir.glob("*.txt"):
            lyrics = txt.read_text(encoding="utf-8", errors="ignore").strip()
            if len(lyrics) == 0:
                continue

            items.append(
                Item(
                    audio_path=None,
                    lyrics=lyrics,
                    label=label,
                    language=None,
                )
            )
    return items

'''

def scan_jamendo_simple(audio_root: str, lyrics_root: str) -> List[Item]:
    aroot = Path(audio_root)
    lroot = Path(lyrics_root)
    audio_map: Dict[str, str] = {}
    for p in aroot.rglob("*"):
        if p.suffix.lower() in AUDIO_EXTS:
            audio_map[p.stem] = str(p)

    items: List[Item] = []
    for lp in lroot.rglob("*"):
        if lp.suffix.lower() not in {".txt", ".lrc"}:
            continue
        stem = lp.stem
        lyrics = lp.read_text(encoding="utf-8", errors="ignore")
        lang = detect_language(clean_lyrics(lyrics))
        items.append(Item(audio_path=audio_map.get(stem), lyrics=lyrics, label=None, language=lang))
    return items



def load_lyrics_only(csv_path: str):
    """
    Load lyrics-only dataset from a CSV file.
    Expected columns: id, language, title, lyrics
    """
    import pandas as pd
    from .datasets import Item

    df = pd.read_csv(csv_path)

    items = []
    for _, row in df.iterrows():
        items.append(
            Item(
                audio_path=None,
                lyrics=row["lyrics"],
                label=row["language"],     # use language as ground truth
                language=row["language"],
            )
        )

    return items

'''