"""Style and path check for the repository's markdown (notes/DECISIONS.md P4).

    python3 tools/check_docs.py        # prints path:line: rule: match, exits 1 on any hit

Word rules read prose only: fenced and indented code, inline code, URLs and dotted tokens (hostnames, file names)
are removed first. The tokens ClaudeBot, Claude-Web and anthropic-ai, and "agent" after generic, every, Claude or
user, are robots.txt facts and pass. Paths: markdown link targets and backticked tokens under a top-level folder
must be tracked, unless git ignores them. Not checked: a first line restating its header, person names, anchors.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP = ("data/", "model/", "experiments/", "notes/", "tests/", "tools/")
EXT = re.compile(r"\.(py|md|csv|json|jsonl|txt|tsv|log|sh|toml|out)$")

WORDS = [
    ("em dash", re.compile("—")),
    ("person", re.compile(r"\b(I|we|We|our|Our|us|Us|me|my|My|himself|herself|owner's)\b|\b[Tt]he owner\b")),
    ("process", re.compile(r"\b(subagents?|reviewers?|orchestrat\w*|sign-off|signed off|approved|authori[sz]ed|"
                           r"ruled (?:that|on)|rulings?|handoff|(?:this|next|last|previous|earlier) session|"
                           r"ChatGPT|GPT(?:-\d)?)\b|\bClaude\b(?!\s+agents?\b)")),
    ("stock", re.compile(r"(?i)\b(delve\w*|crucial\w*|leverag\w*|seamless\w*|comprehensive\w*|notably|"
                         r"worth noting|robust(?!\s+(?:SDs?|standard|regression|estimat|statistic|z)))\b")),
    ("hedge", re.compile(r"(?i)\b(it should be noted|it is important to|needless to say|in order to)\b")),
]
AGENT = re.compile(r"\bagents?\b")
AGENT_OK = re.compile(r"(?:\bgeneric|\bevery|\bClaude|\b[Uu]ser)[\s-]+$")
STRIP = [re.compile(p) for p in (r"`[^`]*`", r"https?://\S+", r"\bClaudeBot\b|\bClaude-Web\b|\banthropic-ai\b",
                                 r"\b[\w-]+(?:\.[\w-]+)+\b")]
BOLD = re.compile(r"\*\*([^*]+)\*\*")
LINK = re.compile(r"\]\(([^)#\s]+)[^)]*\)")
TICK = re.compile(r"`([A-Za-z0-9_./-]+)`")
SCRATCH = re.compile(r"(?i)(^|[_./-])(draft|scratch|tmp|wip|untitled|backup|bak|old|copy)([_./-]|$)")


def git(*args, stdin=None):
    return subprocess.run(["git", *args], cwd=ROOT, input=stdin, capture_output=True, text=True).stdout


def prose_lines(text):
    """(line number, line) for lines outside fenced or indented code."""
    fence, prev_code, prev_blank = False, False, True
    for i, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        code = fence or (line.startswith("    ") and (prev_blank or prev_code))
        prev_code, prev_blank = code and not fence, not line.strip()
        if not code:
            yield i, line


def strip(line):
    for p in STRIP:
        line = p.sub(" ", line)
    return line


def word_hits(line, prev=""):
    """Rule hits on one prose line; prev is the line before, so a wrapped "Claude agents" still passes."""
    bare = strip(line)
    out = [(rule, m.group(0)) for rule, p in WORDS for m in p.finditer(bare)]
    out += [("process", m.group(0)) for m in AGENT.finditer(bare)
            if not AGENT_OK.search(strip(prev).rstrip() + " " + bare[:m.start()])]
    spans = BOLD.findall(line)
    out += [("bold", s[:40]) for s in spans if len(s) > 60]
    if len(spans) >= 3:
        out.append(("bold", f"{len(spans)} bold spans"))
    return out


def path_refs(md, line):
    for m in LINK.finditer(line):
        p = m.group(1)
        if not p.startswith(("http", "mailto")):
            yield p, str(Path(md).parent / p)
    for m in TICK.finditer(line):
        p = m.group(1)
        if p.startswith(TOP) and (EXT.search(p) or p.endswith("/") or "." not in Path(p).name):
            yield p, p


def check():
    files = git("ls-files", "--cached", "--others", "--exclude-standard").split("\n")
    tracked = {f for f in files if f}
    dirs = {str(p) for f in tracked for p in Path(f).parents}
    hits = [(f, 0, "filename", f) for f in sorted(tracked) if SCRATCH.search(f)]
    refs = []
    for md in sorted(f for f in tracked if f.endswith(".md")):
        prev = ""
        for i, line in prose_lines((ROOT / md).read_text(encoding="utf-8")):
            hits += [(md, i, rule, match) for rule, match in word_hits(line, prev)]
            prev = line
            for shown, rel in path_refs(md, line):
                norm = os.path.normpath(rel).replace("\\", "/")
                if any(c in shown for c in "*<>{}") or norm in tracked or norm in dirs:
                    continue
                refs.append((md, i, shown, norm))
    ignored = set(git("check-ignore", "--stdin", stdin="\n".join(r[3] for r in refs)).split("\n"))
    hits += [(md, i, "path", shown) for md, i, shown, norm in refs if norm not in ignored]
    return hits


def main():
    hits = check()
    for path, line, rule, match in hits:
        print(f"{path}:{line}: {rule}: {match}")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
