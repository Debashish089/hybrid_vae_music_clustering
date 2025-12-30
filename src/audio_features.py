\
import numpy as np
import librosa

def load_audio(path: str, sr: int = 22050, duration: float | None = 30.0, mono: bool = True):
    try:
        y, sr = librosa.load(path, sr=sr, mono=mono, duration=duration)
        if y is None or len(y) == 0:
            raise ValueError("Empty audio")
        return y, sr
    except Exception as e:
        # Signal caller to skip this file
        return None, None


def mfcc_features(y: np.ndarray, sr: int, n_mfcc: int = 40, hop_length: int = 512):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / (mfcc.std(axis=1, keepdims=True) + 1e-8)
    return mfcc.astype(np.float32)  # [n_mfcc, T]

def melspec_features(y: np.ndarray, sr: int, n_mels: int = 128, hop_length: int = 512, n_fft: int = 2048):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length, n_fft=n_fft, power=2.0)
    S = librosa.power_to_db(S, ref=np.max)
    S = (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-8)
    return S.astype(np.float32)  # [n_mels, T]

def pool_time(feat: np.ndarray, kind: str = "meanstd"):
    # feat: [F, T] -> vector
    if kind == "mean":
        return feat.mean(axis=1)
    if kind == "meanstd":
        return np.concatenate([feat.mean(axis=1), feat.std(axis=1)])
    raise ValueError(f"Unknown pool kind: {kind}")
