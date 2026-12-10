"""Where the git-ignored data lives: the caches (data/.cache) and the spectrogram shards (data/spectrograms).

By default both sit in this checkout's own data folder. A git worktree has neither, so the environment variable
CHIRP_DATA_ROOT can name another checkout's data folder to read them from:

    CHIRP_DATA_ROOT=/path/to/main/checkout/data uv run --offline --with pytest pytest

Only reads follow the variable. The tracked inputs (records.csv, decoded.csv, clips.csv, splits/, TEST_LOCK) always
come from this checkout. The test lock holds when TEST_LOCK exists in this checkout or in the data root
(baselines.lock_files), so neither the variable nor a checkout without the file can switch it off. Run and score
output must stay out of a data root that is not this checkout's own: refuse_foreign_output stops a trainer or scorer whose --out lies
inside it.
"""
import os
from pathlib import Path

ENV = "CHIRP_DATA_ROOT"
REPO = Path(__file__).resolve().parents[1]
OWN = REPO / "data"
DATA = Path(os.environ[ENV]).expanduser().resolve() if os.environ.get(ENV) else OWN
CACHE = DATA / ".cache"
SPECTRO = DATA / "spectrograms"
FOREIGN = DATA != OWN.resolve()

if FOREIGN and not DATA.is_dir():
    raise SystemExit(f"{ENV}={DATA} is not a folder")


def refuse_foreign_output(path):
    """Stop when path lies inside a data root named by CHIRP_DATA_ROOT that is not this checkout's own."""
    p = Path(path).resolve()
    if FOREIGN and (p == DATA or DATA in p.parents):
        raise SystemExit(f"refused: {p} is inside {ENV}={DATA}, which this checkout only reads; "
                         f"write under {OWN} instead")
    return Path(path)
