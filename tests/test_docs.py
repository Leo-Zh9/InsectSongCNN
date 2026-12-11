"""The markdown style and path check in tools/check_docs.py (notes/DECISIONS.md P4)."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import check_docs as cd  # noqa: E402


def rules(line, prev=""):
    return [rule for rule, _ in cd.word_hits(line, prev)]


@pytest.mark.parametrize("line, rule", [
    ("We trained it.", "person"), ("Scored on our split.", "person"), ("the owner chose it", "person"),
    ("a reviewer read it", "process"), ("the agents agreed", "process"), ("asked ChatGPT", "process"),
    ("a robust result", "stock"), ("in order to fit", "hedge"), ("fast — slow", "em dash"),
    ("**" + "x" * 61 + "**", "bold"), ("**a** **b** **c**", "bold"),
])
def test_rule_hits(line, rule):
    assert rule in rules(line)


@pytest.mark.parametrize("line, prev", [
    ("Trained xd_N1 at seed 0. Scored 73.2% top-1.", ""),
    ("robots.txt disallows Claude agents", ""), ("a generic agent is answered 429", ""),
    ("User-agent: ClaudeBot, Claude-Web and anthropic-ai", ""), ("blocks every agent", ""),
    ("agents from the site", "its robots.txt disallows Claude"),
    ("hosted at idigbio.gbif.us", ""), ("3 robust SDs from its median", ""),
    ("`we` in code and https://example.org/our/page", ""), ("US 8885 recordings", ""),
])
def test_clean_lines_pass(line, prev):
    assert rules(line, prev) == []


def test_code_blocks_are_not_prose():
    text = "We ran\n```\nwe run\n```\nsome text\n\n    our code\n- item\n    continued our\n"
    assert [i for i, _ in cd.prose_lines(text)] == [1, 5, 6, 8, 9, 10]


def test_path_refs():
    refs = list(cd.path_refs("notes/X.md", "see [a](../README.md), `experiments/none.json` and `model.cnn`"))
    assert refs == [("../README.md", "notes/../README.md"), ("experiments/none.json", "experiments/none.json")]


def test_scratch_filenames():
    assert cd.SCRATCH.search("notes/draft_plan.md") and cd.SCRATCH.search("data/old/x.csv")
    assert not cd.SCRATCH.search("data/splits_v1/exp1_fold1.csv") and not cd.SCRATCH.search("model/cold.py")


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_repository_docs_pass():
    hits = cd.check()
    assert not hits, "\n".join(f"{p}:{n}: {r}: {m}" for p, n, r, m in hits[:50])
