"""Run the 30 formal training runs one at a time, in priority order, under the rules of
the training plan's runner rules. Results are read from <out>/manifest.jsonl, never from exit codes.

    nohup caffeinate -i -s uv run python model/run_matrix.py >> data/.cache/runs/matrix.log 2>&1 &

Stops write "STOPPED: <reason>" as the last line and exit 1; relaunch only after a manual review, with the
matching flag (--first-run-cleared, --shuffled-cleared, --cleared-triggers N, --budget-days D).
Files in <out>: runner.lock, frozen.json, attempts.jsonl (budget ledger), checks.json, <run>.log.
"""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import baselines, train  # noqa: E402
from model import evaluate as ev  # noqa: E402

FIRST = "exp1_fold1_A_s0"
SHUFFLED = "exp1_fold1_A_s0_shuffled"
DROPPABLE = ("exp2_draw0_B_s0", "exp3_acrididae_B_s0")
SWING_MAX = 0.10
DEFAULT_SPEED = {"A": 20.45e-3, "C": 0.42e-3}          # s per counted sample until measured
FAILED = ("diverged", "unstable")


class Stop(Exception):
    pass


# ---------- the matrix ----------

def spec(split, model, seed=0, shuffled=False, control=None):
    name = f"{split}_{model}_s{seed}" + ("_shuffled" if shuffled else "") + (f"_{control}" if control else "")
    return {"name": name, "split": split, "model": model, "seed": seed, "shuffled": shuffled, "control": control}


def matrix():
    cf = ev.CONTROL_FILES
    out = [spec("exp1_fold1", "A"), spec("exp1_fold1", "A", shuffled=True)]
    out += [spec(f, "A") for f in ev.FILES if f != "exp1_fold1"]
    out += [spec(f, "A", s) for f in cf for s in (1, 2)]
    out += [spec(f, "A", control=c) for f in cf for c in ("bg", "matched")]
    out += [spec(f, "C") for f in cf] + [spec(f, "B") for f in cf]
    expected = [n for f in ev.FILES for n in ev.expected_runs(f)]
    names = [s["name"] for s in out]
    assert sorted(names) == sorted(expected) and len(set(names)) == len(names) == 30, "matrix differs from evaluate"
    return out


def train_command(target, s, out):
    argv = [sys.executable, str(ROOT / "model" / "train.py"), "--split", s["split"], "--model", s["model"],
            "--seed", str(s["seed"]), "--out", str(out), "--device", "mps", "--resume"]
    argv += ["--shuffle-labels"] if s["shuffled"] else []
    argv += ["--control", s["control"]] if s["control"] else []
    return argv + (["--rerun"] if target.endswith("_r1") else [])


# ---------- defaults that touch the real data ----------

def real_samples(specs):
    """Counted samples per epoch (train windows + val windows / 3), as in the budget."""
    from model import data as md
    records = baselines.load_rows()
    cache, out = {}, {}
    for s in specs:
        key = (s["split"], s["control"])
        if key not in cache:
            ix = md.Index(s["split"], md.DATA / "clips.csv", records, control=s["control"])
            cache[key] = len(ix.windows("train")) + len(ix.windows("val")) / 3
        out[s["name"]] = cache[key]
    return out


def real_frozen():
    out = {f"split_sha:{f}": train.split_sha(f) for f in ev.FILES}
    for f in ev.CONTROL_FILES:
        out[f"both:{f}"] = train.file_sha(ev.SCORED / f"{f}_both.csv")
    out["judged"] = train.file_sha(ev.JUDGED)
    return out


def real_train_running():
    r = subprocess.run(["pgrep", "-f", "model/train.py"], capture_output=True, text=True)
    return bool(r.stdout.strip())


def real_chmod():
    subprocess.run(["chmod", "-R", "a-w", str(ROOT / "data" / "spectrograms")], check=True)


def real_shuffled_rows(run_dir):
    """Val rows of exp1_fold1 (baselines' step-3 file, B0 included) with A_shuffled and the train median."""
    subprocess.run([sys.executable, str(ROOT / "model" / "evaluate.py"), "predict", "--run", str(run_dir),
                    "--eval", "val"], check=True)
    records = baselines.load_rows()
    rows = ev.scored_rows("exp1_fold1", "val", records)
    pred = ev.rec_mean(ev.read_preds(Path(run_dir), "val"))
    if set(pred) != {r["recording_id"] for r in rows}:
        raise Stop("shuffled A's val predictions and the baselines' val rows cover different recordings")
    tr_rows, _ = baselines.populations("exp1_fold1", records, baselines.song_windows(), "val")
    med = float(np.median([float(r["y"]) for r in tr_rows]))
    for r in rows:
        r["A_shuffled"], r["train_median"] = pred[r["recording_id"]], med
    return rows


def shuffled_verdict(rows, n=None):
    """Delta = A_shuffled - val_median (metrics.bootstrap: models[1] - models[0]); warn only if
    its CI lies entirely below 0, i.e. shuffled A reliably beats the best constant on this val."""
    med = float(np.median([r["y"] for r in rows]))
    rows = [dict(r, val_median=med) for r in rows]
    kw = {} if n is None else {"n": n}
    d = ev.boot(rows, "pooled_mae", ["val_median", "A_shuffled"], "person", **kw)["delta"]
    side = {m: ev.boot(rows, "pooled_mae", [m, "A_shuffled"], "person", **kw)["delta"]
            for m in ("B0", "train_median") if m in rows[0]}
    return ev.below_zero(d["ci"]), {"vs_val_median": d, "beside": side}


# ---------- the runner ----------

class Runner:
    def __init__(self, out, specs=None, command=train_command, samples=None, frozen=real_frozen,
                 train_running=real_train_running, chmod=real_chmod, shuffled_rows=real_shuffled_rows,
                 budget_days=5.0, first_run_cleared=False, shuffled_cleared=False, cleared_triggers=0,
                 watchdog_s=90 * 60, grace_s=60, poll_s=30, cap=None, boot_n=None):
        self.out = Path(out)
        self.specs = specs if specs is not None else matrix()
        self.command, self.frozen_fn, self.train_running = command, frozen, train_running
        self.chmod, self.shuffled_rows = chmod, shuffled_rows
        self._samples = samples
        self.limit_s = budget_days * 86400
        self.first_run_cleared, self.shuffled_cleared = first_run_cleared, shuffled_cleared
        self.cleared_triggers = cleared_triggers
        self.watchdog_s, self.grace_s, self.poll_s = watchdog_s, grace_s, poll_s
        self.cap = cap if cap is not None else train.epoch_cap()
        self.boot_n = boot_n
        self.ledger = self.out / "attempts.jsonl"
        self.dropped, self.failed_once = set(), set()

    # ----- small helpers -----

    def say(self, msg):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)

    def lines(self, path, torn_ok=False):
        """JSON lines; with torn_ok, a last line still being written is skipped."""
        p = self.out / path if not isinstance(path, Path) else path
        rows = [x for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
        out = []
        for i, x in enumerate(rows):
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:
                if not (torn_ok and i == len(rows) - 1):
                    raise
        return out

    def log_event(self, **e):
        with open(self.ledger, "a") as f:
            f.write(json.dumps(e) + "\n")

    def history(self, run):
        return self.lines(self.out / run / "history.jsonl", torn_ok=True)

    @staticmethod
    def base(run):
        return run[:-3] if run.endswith("_r1") else run

    def model_of(self, run):
        return next(s["model"] for s in self.specs if s["name"] == self.base(run))

    @property
    def samples(self):
        if self._samples is None:
            self._samples = real_samples(self.specs)
        return self._samples

    # ----- launch-time setup -----

    def lock(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock_fd = open(self.out / "runner.lock", "w")
        try:
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop("another runner holds runner.lock")

    def load_frozen(self):
        p = self.out / "frozen.json"
        if p.exists():
            self.frozen = json.loads(p.read_text())
        elif self.lines("manifest.jsonl") or self.lines("attempts.jsonl"):
            raise Stop("runs exist but frozen.json is missing; it is never regenerated")
        else:
            self.frozen = self.frozen_fn()
            p.write_text(json.dumps(self.frozen, indent=1))

    def close_dangling(self):
        """A start with no end means the runner died: count it up to the run's last write."""
        events = self.lines(self.ledger)
        ended = {(e["run"], e["attempt"]) for e in events if e["event"] == "end"}
        for e in events:
            if e["event"] == "start" and (e["run"], e["attempt"]) not in ended:
                last = [p.stat().st_mtime for p in (self.out / e["run"] / "history.jsonl", self.out / f"{e['run']}.log")
                        if p.exists()]
                wall = max([e["t"]] + last) - e["t"]
                self.log_event(event="end", run=e["run"], attempt=e["attempt"], wall=wall, outcome="runner died")
                self.say(f"{e['run']}: attempt {e['attempt']} had no end; counted {wall:.0f} s")

    # ----- time -----

    def run_seconds(self, run, running=0.0):
        """The larger of its attempts' wall time (plus a running attempt's) and its history's
        train_s + val_s (which covers time the ledger lost)."""
        walls = sum(e["wall"] for e in self.lines(self.ledger) if e["event"] == "end" and e["run"] == run)
        hist = sum(h["train_s"] + h["val_s"] for h in self.history(run))
        return max(walls + running, hist)

    def runs_seen(self):
        return {e["run"] for e in self.lines(self.ledger)} | {p.parent.name for p in self.out.glob("*/history.jsonl")}

    def elapsed(self, current=None, running=0.0):
        return sum(self.run_seconds(r, running if r == current else 0.0) for r in self.runs_seen() | {current} - {None})

    def speed(self, model):
        spent, work = 0.0, 0.0
        for r in self.runs_seen():
            ep = len(self.history(r))
            if ep and self.base(r) in self.samples and self.model_of(r) == model:
                spent += self.run_seconds(r)
                work += self.samples[self.base(r)] * ep
        if work:
            return spent / work
        return self.speed("A") if model == "B" else DEFAULT_SPEED[model]

    # ----- per name -----

    def todo(self, s, m):
        """The run still to do for this name and its epochs left, or None if settled."""
        n = s["name"]
        if n + "_r1" in m or m.get(n, {}).get("status") == "done" or n in self.dropped:
            return None
        target = n + "_r1" if m.get(n, {}).get("status") in FAILED else n
        return target, max(self.cap - len(self.history(target)), 0)

    def projected(self, m, skip=()):
        total = 0.0
        for s in self.specs:
            t = self.todo(s, m)
            if t and s["name"] not in skip:
                total += self.samples[s["name"]] * self.speed(s["model"]) * t[1]
        return self.elapsed() + total

    def before_start(self, s, m):
        """Returns False if the name is dropped by the budget rule."""
        if self.frozen_fn() != self.frozen:
            raise Stop("split files, scored lists or evaluation lists changed since frozen.json")
        if self.train_running():
            raise Stop("a model/train.py is still running")
        n_failed = sum(1 for e in m.values() if e["status"] in FAILED)
        if n_failed >= 3 and n_failed > self.cleared_triggers:
            raise Stop(f"{n_failed} runs diverged or unstable (escalation); --cleared-triggers {n_failed} after a manual review")
        if s["name"] in DROPPABLE:
            if self.projected(m) > self.limit_s:
                for d in DROPPABLE:
                    if self.todo(next(x for x in self.specs if x["name"] == d), m):
                        self.dropped.add(d)
                        self.say(f"{d}: dropped by budget rule")
                return False
        elif self.projected(m, skip=DROPPABLE) > self.limit_s:
            raise Stop(f"projected {self.projected(m, skip=DROPPABLE) / 86400:.2f} d is over the "
                       f"{self.limit_s / 86400:g} d limit")
        return True

    def kill(self, proc):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(self.grace_s)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    def attempt(self, target, s):
        k = 1 + sum(1 for e in self.lines(self.ledger) if e["event"] == "start" and e["run"] == target)
        t0 = time.time()
        self.log_event(event="start", run=target, attempt=k, t=t0)
        self.say(f"{target}: attempt {k}")
        with open(self.out / f"{target}.log", "a") as log:
            proc = subprocess.Popen(self.command(target, s, self.out), stdout=log, stderr=subprocess.STDOUT,
                                    cwd=ROOT, start_new_session=True)
            outcome = None
            try:
                while proc.poll() is None:
                    time.sleep(self.poll_s)
                    h = self.out / target / "history.jsonl"
                    progress = max(t0, h.stat().st_mtime if h.exists() else t0)
                    now = time.time()
                    if now - progress > self.watchdog_s:
                        outcome = "hang"
                    elif self.elapsed(target, now - t0) >= self.limit_s:
                        outcome = "hard limit"
                    if outcome:
                        self.kill(proc)
                        break
            except BaseException:
                self.kill(proc)                         # never leave a trainer running unwatched
                raise
        rc = proc.returncode
        line = target in train.read_manifest(self.out)
        outcome = outcome or ("line" if rc == 0 and line else f"exit {rc}" + ("" if line else ", no manifest line"))
        self.log_event(event="end", run=target, attempt=k, wall=time.time() - t0, rc=rc, outcome=outcome)
        self.say(f"{target}: {outcome}")
        return outcome

    # ----- checks after a name is settled -----

    def done_checks(self):
        p = self.out / "checks.json"
        return json.loads(p.read_text()) if p.exists() else []

    def passed(self, check):
        p = self.out / "checks.json"
        p.write_text(json.dumps(self.done_checks() + [check]))

    def after(self, s, m):
        n = s["name"]
        if n == FIRST and n not in self.done_checks() and self.first_run_cleared:
            self.passed(n)                              # recorded, so a later relaunch needs no flag
            self.say("first-run check cleared after review")
        if n == FIRST and n not in self.done_checks():
            r = ev.resolve(m, n)
            f = m[r["run"]].get("flags") if r else None
            if not f or f.get("val_swing") is None or f["val_swing"] > SWING_MAX or f.get("early_best"):
                raise Stop(f"first-run check: {r and r['run']} flags {f}; review its val history "
                           "(--first-run-cleared)")
            self.passed(n)
            self.say(f"first-run check passed: {r['run']} {f}; best val {m[r['run']]['best']:.3f}; "
                     f"projected {self.projected(m) / 86400:.2f} d (worst case, every run to the cap)")
        if n == SHUFFLED and n not in self.done_checks() and self.shuffled_cleared:
            self.passed(n)
            self.say("shuffled check cleared after review")
        if n == SHUFFLED and n not in self.done_checks():
            r = ev.resolve(m, n)
            if not r:
                raise Stop("shuffled A has no run that stands")
            warn, info = shuffled_verdict(self.shuffled_rows(self.out / r["run"]), self.boot_n)
            self.say(f"shuffled check: {json.dumps(info)}")
            if warn:
                raise Stop("shuffled A reliably beats the val median; review before continuing (--shuffled-cleared)")
            self.passed(n)

    # ----- main loop -----

    def run(self):
        try:
            self.lock()
            self.load_frozen()
            self.close_dangling()
            self.chmod()
            for s in self.specs:
                while True:
                    m = train.read_manifest(self.out)
                    t = self.todo(s, m)
                    if t is None:
                        break
                    target = t[0]
                    if not self.before_start(s, m):
                        break
                    outcome = self.attempt(target, s)
                    if outcome == "hard limit":
                        raise Stop(f"budget limit reached during {target}; it resumes from its last epoch "
                                   "if the limit is raised (--budget-days)")
                    if outcome != "line":
                        if target in self.failed_once:
                            raise Stop(f"{target} failed twice ({outcome}); see {target}.log")
                        self.failed_once.add(target)
                if s["name"] not in self.dropped:
                    self.after(s, train.read_manifest(self.out))
            m = train.read_manifest(self.out)
            status = {s["name"]: ("dropped" if s["name"] in self.dropped else
                                  m.get(s["name"] + "_r1", m.get(s["name"], {})).get("status")) for s in self.specs}
            msg = "FINISHED " + json.dumps(status)
            code = 0
        except Stop as e:
            msg, code = f"STOPPED: {e}", 1
        except Exception as e:
            msg, code = f"STOPPED: error: {e!r}", 1
        self.say(msg)
        return code, msg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(train.OUT))
    ap.add_argument("--budget-days", type=float, default=5.0)
    ap.add_argument("--first-run-cleared", action="store_true")
    ap.add_argument("--shuffled-cleared", action="store_true")
    ap.add_argument("--cleared-triggers", type=int, default=0)
    a = ap.parse_args(argv)
    code, _ = Runner(a.out, budget_days=a.budget_days, first_run_cleared=a.first_run_cleared,
                     shuffled_cleared=a.shuffled_cleared, cleared_triggers=a.cleared_triggers).run()
    sys.exit(code)


if __name__ == "__main__":
    main()
