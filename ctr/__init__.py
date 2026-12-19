"""Cut the Rework kit. Unpacks data.tgz into data/ on first use."""
import tarfile as _t
from pathlib import Path as _P

_ROOT = _P(__file__).resolve().parent.parent
if not (_ROOT / "data" / "tasks_dev.jsonl").exists() and (_ROOT / "data.tgz").exists():
    with _t.open(_ROOT / "data.tgz") as _f:
        try:
            _f.extractall(_ROOT, filter="data")
        except TypeError:  # Python versions before the tarfile filter was added
            _f.extractall(_ROOT)
