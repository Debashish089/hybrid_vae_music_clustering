import whisper
from pathlib import Path

AUDIO_ROOT = Path("data/gtzan/genres")
LYRICS_ROOT = Path("data/gtzan_lyrics")
LYRICS_ROOT.mkdir(exist_ok=True)

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

model = whisper.load_model("base")

for genre_dir in AUDIO_ROOT.iterdir():
    if not genre_dir.is_dir():
        continue

    # skipping bangla song folders
    #      
    if genre_dir.name.lower().startswith("bangla"):
        print(f"Skipping Bangla folder: {genre_dir.name}")
        continue

    out_dir = LYRICS_ROOT / genre_dir.name
    out_dir.mkdir(exist_ok=True)

    for audio_file in genre_dir.iterdir():
        if audio_file.suffix.lower() not in AUDIO_EXTS:
            continue

        out_txt = out_dir / (audio_file.stem + ".txt")
        if out_txt.exists():
            print(f"Skipping existing lyrics for {audio_file.name}")
            continue

        print(f"Transcribing {audio_file.name}")
        try:
            lang = "bn" if genre_dir.name.lower() == "bangla" else None

            result = model.transcribe(
                str(audio_file),
                language=lang,
                task="transcribe"
            )

            out_txt.write_text(result["text"], encoding="utf-8")
        except Exception as e:
            print("Failed:", audio_file.name, e)
















'''

import whisper
from pathlib import Path

AUDIO_ROOT = Path("data/gtzan/genres")
LYRICS_ROOT = Path("data/gtzan_lyrics")
LYRICS_ROOT.mkdir(exist_ok=True)

model = whisper.load_model("base")

for genre_dir in AUDIO_ROOT.iterdir():
    if not genre_dir.is_dir():
        continue

    out_dir = LYRICS_ROOT / genre_dir.name
    out_dir.mkdir(exist_ok=True)

    for wav in genre_dir.glob("*.wav"):
        out_txt = out_dir / (wav.stem + ".txt")
        if out_txt.exists():
            print(f"Skipping existing lyrics for {wav.name}")
            continue

        print(f"Transcribing {wav}")
        try:
            result = model.transcribe(str(wav))
            out_txt.write_text(result["text"], encoding="utf-8")
        except Exception as e:
            print("Failed:", wav.name, e)

'''