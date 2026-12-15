"""Style and path check for the repository's markdown (notes/DECISIONS.md P4).

    python3 tools/check_docs.py        # prints path:line: rule: match, exits 1 on any hit

Word rules read prose only: fenced and indented code, inline code, URLs and dotted tokens (hostnames, file names)
are removed first. The name of an AI assistant, its maker or its crawler tokens hits anywhere on a line, a code
span included; "agent" after generic, every or user is a robots.txt fact and passes. A passive (a form of "be"
with a participle) hits unless the participle is an adjective of PASSIVE_OK. Paths: markdown link targets and
backticked tokens under a top-level folder must be tracked, unless git ignores them; a link's #anchor must name a
heading of its file, by GitHub's slug rule. Not checked: a first line restating its header, person names.
One section speaks in the author's first person: under the headings of FIRST_PERSON, "I", "me" and "my" pass; every
other rule, "we" and "our" included, still applies there.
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
                           r"ChatGPT|GPT(?:-\d)?)\b")),
    ("stock", re.compile(r"(?i)\b(delve\w*|crucial\w*|leverag\w*|seamless\w*|comprehensive\w*|notably|"
                         r"worth noting|robust(?!\s+(?:SDs?|standard|regression|estimat|statistic|z)))\b")),
    ("hedge", re.compile(r"(?i)\b(it should be noted|it is important to|needless to say|in order to)\b")),
]
PASSIVE = re.compile(r"(?i)\b(is|are|was|were|be|been|being)\s+(?:(?:not|never|also|then|first|only|later|still|"
                     r"already|each|all)\s+)?(\w+ed|built|chosen|done|drawn|given|held|kept|left|made|met|put|read|"
                     r"run|seen|set|shown|split|taken|told|written|found|cut|lost|known|frozen|begun)\b")
PASSIVE_OK = {"unchanged", "untested", "unused", "unknown", "unlabelled", "locked", "balanced"}
AGENT = re.compile(r"\bagents?\b")
AGENT_OK = re.compile(r"(?:\bgeneric|\bevery|\b[Uu]ser)[\s-]+$")
ASSISTANT = re.compile(r"(?i)claude|anthropic")     # read on the whole line, code spans and URLs included
STRIP = [re.compile(p) for p in (r"`[^`]*`", r"https?://\S+", r"\b[\w-]+(?:\.[\w-]+)+\b")]
BOLD = re.compile(r"\*\*([^*]+)\*\*")
LINK = re.compile(r"\]\(([^)#\s]+)[^)]*\)")
ANCHOR = re.compile(r"\]\(([^)#\s]*)#([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.*?)(?:\s+#+)?\s*$")
TICK = re.compile(r"`([A-Za-z0-9_./-]+)`")
FIRST_PERSON = {("README.md", "The short paper")}
FIRST_PERSON_OK = {"I", "me", "my", "My"}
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
    """Rule hits on one prose line; prev is the line before, so a wrapped "user agents" still passes."""
    bare = strip(line)
    out = [(rule, m.group(0)) for rule, p in WORDS for m in p.finditer(bare)]
    out += [("assistant", m.group(0)) for m in ASSISTANT.finditer(line)]
    out += [("passive", m.group(0)) for m in PASSIVE.finditer(bare) if m.group(2).lower() not in PASSIVE_OK]
    out += [("process", m.group(0)) for m in AGENT.finditer(bare)
            if not AGENT_OK.search(strip(prev).rstrip() + " " + bare[:m.start()])]
    spans = BOLD.findall(line)
    out += [("bold", s[:40]) for s in spans if len(s) > 60]
    if len(spans) >= 3:
        out.append(("bold", f"{len(spans)} bold spans"))
    return out


def slug(heading):
    """GitHub's anchor for a heading: markup dropped, lower case, punctuation bar - and _ removed, spaces to -."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).replace("`", "").replace("*", "")
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def anchors(text):
    """The anchors of a markdown file's headings; a repeated slug gets -1, -2 and so on, as on GitHub."""
    seen, out = {}, set()
    for _, line in prose_lines(text):
        m = HEADING.match(line)
        if m:
            s = slug(m.group(1))
            out.add(f"{s}-{seen[s]}" if s in seen else s)
            seen[s] = seen.get(s, 0) + 1
    return out


def anchor_hits(md, text, read):
    """(line, link) for each #anchor link of md that names no heading of its target; read(path) gives a file's text."""
    for i, line in prose_lines(text):
        for m in ANCHOR.finditer(line):
            target = os.path.normpath(str(Path(md).parent / m.group(1))).replace("\\", "/") if m.group(1) else md
            body = text if target == md else read(target)
            if body is not None and target.endswith(".md") and m.group(2) not in anchors(body):
                yield i, m.group(0)[2:-1]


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

    def read(path):
        return (ROOT / path).read_text(encoding="utf-8") if path in tracked else None

    for md in sorted(f for f in tracked if f.endswith(".md")):
        prev, text, section = "", (ROOT / md).read_text(encoding="utf-8"), None
        hits += [(md, i, "anchor", link) for i, link in anchor_hits(md, text, read)]
        for i, line in prose_lines(text):
            if line.startswith("## "):
                section = line[3:].strip()
            mine = (md, section) in FIRST_PERSON
            hits += [(md, i, rule, match) for rule, match in word_hits(line, prev)
                     if not (mine and rule == "person" and match in FIRST_PERSON_OK)]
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
