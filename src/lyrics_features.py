\
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from langdetect import detect
except Exception:
    detect = None

def clean_lyrics(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"\[.*?\]", " ", text)
    # keep Bengali unicode block too
    text = re.sub(r"[^\w\s\u0980-\u09FF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def detect_language(text: str) -> str | None:
    if detect is None:
        return None
    try:
        return detect(text)
    except Exception:
        return None

class LyricsTfidfEmbedder:
    def __init__(self, max_features: int = 5000, ngram_range=(1, 2), min_df=2):
        self.vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, min_df=min_df)
        self.fitted = False

    def fit(self, texts: list[str]):
        texts = [clean_lyrics(t) for t in texts]
        self.vec.fit(texts)
        self.fitted = True
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Embedder not fitted. Call fit() first.")
        texts = [clean_lyrics(t) for t in texts]
        X = self.vec.transform(texts)
        return X.toarray().astype(np.float32)
