"""Builds the Hugging Face folder for release v1: the six weight files and their side files from
data/.cache/release/v1/ (tools/export_release.py), a README.md made from chirp_thermometer/MODEL_CARD.md, and credits
for every training recording. Writes data/.cache/release/hf/ (git-ignored). CPU, seconds, no training.

    uv run --offline python -I tools/build_hf_release.py --repo USER/chirp-thermometer

README.md is the card with a Hugging Face header (licence cc-by-nc-sa-4.0), repository paths turned into links to the
GitHub repository and {HF_REPO} filled in. Credits list recording id, source, licence, rights holder and link, never a
temperature label:
- credits/xeno-canto_fold1_train.csv: the fold-1 train recordings both tasks draw (model.score_flagship.populations);
- credits/added_sources.csv: the training rows of experiments/expand_data/attribution.csv;
- ECOSoundSet and Meteostat are credited in the card, as their licences ask.
Stops when a weight file differs from the manifest's sha256.
"""
import argparse, contextlib, csv, hashlib, io, json, os, re, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from model import baselines, score_flagship as sf  # noqa: E402

SRC = ROOT / "data/.cache/release/v1"
OUT = ROOT / "data/.cache/release/hf"
GITHUB = "https://github.com/Leo-Zh9/InsectSongCNN/blob/main/"
HEADER = """---
license: cc-by-nc-sa-4.0
library_name: pytorch
pipeline_tag: audio-classification
tags:
- bioacoustics
- orthoptera
- insects
- temperature
- audio
---

"""


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def card(repo):
    text = (ROOT / "chirp_thermometer/MODEL_CARD.md").read_text().replace("{HF_REPO}", repo)

    def link(m):
        path = m.group(1)
        target = path.split("#")[0].rstrip("/")
        if target and (ROOT / target).exists() and not target.startswith("data/.cache"):
            return f"[`{path}`]({GITHUB}{path})"
        return m.group(0)
    return HEADER + re.sub(r"(?<!\[)`([A-Za-z_][\w./#-]*)`", link, text)


def credits_fold1():
    with contextlib.redirect_stdout(io.StringIO()):
        records = baselines.load_rows()
    train_ids, _ = sf.populations(records)
    keep = set(train_ids)
    rows = []
    for r in csv.DictReader(open(ROOT / "data/records.csv")):
        if r["recording_id"] in keep:
            num = r["recording_id"].removeprefix("XC")
            rows.append({"recording_id": r["recording_id"], "source": "xeno-canto",
                         "licence": r["license"].rstrip("/").split("/licenses/")[-1],
                         "rights_holder": r["recordist"], "url": f"https://xeno-canto.org/{num}"})
    assert len(rows) == len(keep), (len(rows), len(keep))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Hugging Face model repository, USER/NAME")
    a = ap.parse_args()
    manifest = json.load(open(SRC / "manifest.json"))
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "credits").mkdir(parents=True)
    for name, meta in manifest["files"].items():
        want = meta["sha256"] if isinstance(meta, dict) else meta
        if sha256(SRC / name) != want:
            raise SystemExit(f"{name} differs from the manifest")
        os.link(SRC / name, OUT / name)
    shutil.copy2(SRC / "manifest.json", OUT / "manifest.json")
    (OUT / "README.md").write_text(card(a.repo))
    fields = ["recording_id", "source", "licence", "rights_holder", "url"]
    with open(OUT / "credits/xeno-canto_fold1_train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(credits_fold1())
    with open(OUT / "credits/added_sources.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in csv.DictReader(open(ROOT / "experiments/expand_data/attribution.csv")):
            if r["part"] == "train":
                w.writerow({k: r[k] for k in fields})
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{sum(1 for p in OUT.rglob('*') if p.is_file())} files, {total / 1e6:.1f} MB -> data/.cache/release/hf")


if __name__ == "__main__":
    main()
