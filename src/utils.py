\
import json
import time
from pathlib import Path

def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")

def ensure_dir(p: str | Path):
    Path(p).mkdir(parents=True, exist_ok=True)

def save_json(obj, path: str | Path):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def latest_run_dir(root: str = "runs"):
    rootp = Path(root)
    if not rootp.exists():
        return None
    dirs = [d for d in rootp.iterdir() if d.is_dir()]
    if not dirs:
        return None
    return str(sorted(dirs, key=lambda d: d.name)[-1])
