"""Checks the storage additions to prepare_data.py: octave bands, the band profile, the dual
decode and its hashes, the song rule, and recovery after a crash between shard files.

    uv run python tests/test_storage.py
"""
import csv
import json
import shutil
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import prepare_data as pd  # noqa: E402
import song_rule  # noqa: E402

rng = np.random.default_rng(0)
SPEC = pd.Spec(256, 64)


def tone(sr, seconds, freq, amp=0.5):
    t = np.arange(int(sr * seconds)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def band_db(oenv, b):
    return float(np.median(oenv[:, b].astype(np.float64)))


def test_octave_tone():
    """A tone in the middle of a band reads its own power there and little next door."""
    sr = 96_000
    o = pd.octave_envelopes(tone(sr, 10, 2828), sr, 2)
    want = 10 * np.log10(0.5 ** 2 / 2)          # sine power a^2 / 2, -9.03 dB
    got = band_db(o, 1)
    assert abs(got - want) < 0.5, (got, want)
    assert band_db(o, 0) < want - 20 and band_db(o, 2) < want - 20, (band_db(o, 0), band_db(o, 2))
    print(f"octave tone: 2.83 kHz reads {got:.2f} dB in 2-4 kHz (expected {want:.2f}); "
          f"neighbours {band_db(o, 0):.1f} and {band_db(o, 2):.1f} dB")


def test_octave_noise_adds_up():
    """White noise: the bands' linear powers add up to the power between 1 kHz and the top
    of the last band, short of it only by the dips where adjacent filters cross."""
    sr = 384_000
    x = 0.1 * rng.standard_normal(sr * 10)
    o = pd.octave_envelopes(x, sr, 2).astype(np.float64)
    total = np.mean(np.sum(10 ** (o / 10), axis=1))
    covered = 0.01 * (0.98 * sr / 2 - 1000) / (sr / 2)
    d = 10 * np.log10(total / covered)
    assert -1.5 < d < 0.2, d
    print(f"octave noise: summed bands are {d:+.2f} dB from the covered power "
          f"(crossover dips, tolerance -1.5 to +0.2 dB)")


def test_missing_bands():
    cases = {44_100: [0, 0, 0, 0, 0, 1, 1, 1], 8_000: [0, 0, 1, 1, 1, 1, 1, 1],
             8_400: [0, 0, 1, 1, 1, 1, 1, 1],   # 4-8 kHz would keep only 4.0-4.1 kHz
             250_000: [0, 0, 0, 0, 0, 0, 0, 1], 384_000: [0] * 8}
    for sr, want in cases.items():
        miss = pd.octave_missing(sr)
        assert miss.tolist() == [bool(w) for w in want], (sr, miss)
        o = pd.octave_envelopes(0.01 * rng.standard_normal(sr * 5), sr, 1)
        nan = np.isnan(o[0]).all(axis=1)
        assert (nan == miss).all() and not np.isnan(o[0][~miss]).any(), sr
    print("missing bands: NaN exactly where the band starts at or above Nyquist or is too "
          "narrow to filter (8.4 kHz), and nowhere else")


def test_floor_not_nan():
    """Silence reads the floor; a lone click makes resampling ring below zero, which must
    give the floor, not NaN or -inf."""
    sr = 48_000
    o = pd.octave_envelopes(np.zeros(sr * 5), sr, 1)
    live = o[0][~pd.octave_missing(sr)]
    assert (live == pd.OCT_FLOOR_DB).all()
    x = np.zeros(sr * 5)
    x[sr * 2] = 1.0
    o = pd.octave_envelopes(x, sr, 1)[0][~pd.octave_missing(sr)].astype(np.float32)
    assert np.isfinite(o).all() and o.min() >= pd.OCT_FLOOR_DB, float(o.min())
    assert (o == pd.OCT_FLOOR_DB).any()
    print("floor: silence is exactly -100 dB; a click's negative ringing is floored, never NaN")


def test_band_profile():
    sr = 96_000
    t = np.arange(sr * 10) / sr
    x = 0.5 * np.sin(2 * np.pi * 30_000 * t) * (((t * 50) % 1) < 0.3)   # 50 Hz pulses at 30 kHz
    nb = pd.band_profile(x, sr)
    f, db, score = nb
    live = np.isfinite(f)
    assert nb.shape == (3, pd.NB_BINS) and live.sum() == 47, live.sum()   # 1 to 47 kHz
    k = int(np.nanargmax(db))
    assert abs(f[k] - 30_000) <= 1000 and score[k] > 0.8, (f[k], score[k])
    print(f"band profile: loudest band at {f[k] / 1000:.0f} kHz with modulation score "
          f"{score[k]:.2f}; 47 bands live at 96 kHz, the rest NaN")


def write_wav(path, sr, data):
    """data: samples x channels in -1..1, written as 16-bit PCM."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(data.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())


def test_dual_decode_and_hashes():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "stereo96k.wav"
        sr = 96_000
        left, right = tone(sr, 12, 30_000, 0.3), tone(sr, 12, 5_000, 0.3)
        write_wav(path, sr, np.stack([left, right], axis=1))
        single, sr1, ch1 = pd.decode(str(path))
        a, n, sr2, ch2, kbps = pd.decode_dual(str(path))
        assert (sr1, ch1, sr2, ch2) == (sr, 2, sr, 2)
        assert np.array_equal(single, a), "dual 44.1 kHz output differs from the single decode"
        assert len(n) == 12 * sr and len(a) == 12 * pd.SR
        a2, n2, _, _, _ = pd.decode_dual(str(path))
        assert kbps == 96_000 * 2 * 16 // 1000, kbps
        assert pd.sha256(a) == pd.sha256(a2) and pd.sha256(n) == pd.sha256(n2)
        assert pd.sha256(a) != pd.sha256(a[:-1]) and len(pd.sha256(a)) == 64
        # The native output keeps the 30 kHz channel that 44.1 kHz cannot hold.
        o = pd.octave_envelopes(n, sr, 2)
        assert band_db(o, 4) > -20, band_db(o, 4)
    print("dual decode: 44.1 kHz output bit-identical to the single decode; native output "
          "keeps 96 kHz and the 30 kHz tone; hashes repeat exactly")


def fake_result(rid, sr, seconds=12, nan_band=None):
    native = 0.05 * rng.standard_normal(int(sr * seconds))
    t = np.arange(len(native)) / sr
    native += 0.3 * np.sin(2 * np.pi * 6000 * t) * (((t * 40) % 1) < 0.3)
    audio = np.interp(np.arange(int(pd.SR * seconds)) / pd.SR, t, native).astype(np.float32)
    r = pd.featurise({"recording_id": rid}, audio, native.astype(np.float32), sr, 1, SPEC)
    if nan_band is not None:
        r["oenv"][0, nan_band, 5] = np.nan
    return r


def counts(out, clips_path, decoded_path):
    rows = list(csv.DictReader(open(clips_path)))
    dec = list(csv.DictReader(open(decoded_path)))
    shards = sorted({int(r["shard"]) for r in rows})
    files = sorted(p.name for p in out.glob("*.npy"))
    return rows, dec, shards, files


def test_crash_resume():
    """Kill between files at each step of writing a shard; recover must leave only whole
    shards, with clips.csv, decoded.csv and the arrays agreeing."""
    for crash in ("after_arrays", "after_decoded", "half_clips_line"):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            clips, dec = out / "clips.csv", out / "decoded.csv"
            r0 = [fake_result("XC1", 48_000), fake_result("XC2", 96_000)]
            pd.write_shard(out, clips, dec, 0, r0, SPEC)
            r1 = [fake_result("XC3", 44_100)]
            real = pd.append_rows
            if crash == "after_arrays":
                pd.append_rows = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt)
            elif crash == "after_decoded":
                pd.append_rows = lambda path, *a: (real(path, *a) if path == dec
                                                   else (_ for _ in ()).throw(KeyboardInterrupt))
            try:
                if crash == "half_clips_line":
                    pd.write_shard(out, clips, dec, 1, r1, SPEC)
                    text = clips.read_text()
                    clips.write_text(text[:-30])          # the last append stopped mid-line
                else:
                    try:
                        pd.write_shard(out, clips, dec, 1, r1, SPEC)
                    except KeyboardInterrupt:
                        pass
            finally:
                pd.append_rows = real
            rows, decoded = pd.recover(out, clips, dec)
            r_rows, r_dec, shards, files = counts(out, clips, dec)
            assert shards == [0], (crash, shards)
            assert {d["recording_id"] for d in r_dec} == {"XC1", "XC2"}, (crash, r_dec)
            assert all(f.endswith("_00000.npy") for f in files), (crash, files)
            # Resuming writes shard 1 again and everything lines up.
            pd.write_shard(out, clips, dec, 1, r1, SPEC)
            r_rows, r_dec, shards, files = counts(out, clips, dec)
            assert shards == [0, 1] and len(r_dec) == 3 and len(files) == 10, (crash, shards, files)
            for k in shards:
                n = np.load(out / f"spec_{k:05d}.npy", mmap_mode="r").shape[0]
                assert n == sum(int(r["shard"]) == k for r in r_rows)
            assert len({(r["clip_id"]) for r in r_rows}) == len(r_rows), "duplicate clip rows"
    print("crash and resume: a crash after the arrays, after decoded.csv, or mid-line in "
          "clips.csv leaves only whole shards; the shard is then redone cleanly")


def test_verify_rejects_nan_in_present_band():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        try:
            pd.write_shard(out, out / "c.csv", out / "d.csv", 0,
                           [fake_result("XC9", 48_000, nan_band=2)], SPEC)
        except AssertionError as e:
            assert "NaN outside" in str(e)
            assert not (out / "c.csv").exists() and not (out / "d.csv").exists()
        else:
            raise AssertionError("a NaN in a present band was not caught")
    print("shard check: NaN in a band the recording has is refused before any CSV row is written")


def test_song_rule_and_metric():
    """The rule as config.json states it, and the background metric: with the cut-off from a
    noise-only recording, a song that never stops is erased by the background and a
    30%-duty pulse train is not."""
    rule = song_rule.load_rule()
    assert rule == {"rule": "R3", "stat": "excess_p99_db", "theta_db": 13.0, "silence_max": 0.5}
    rows = [{"excess_p99_db": "13.0000", "digital_silence_frac": "0.1"},
            {"excess_p99_db": "12.9999", "digital_silence_frac": "0.1"},
            {"excess_p99_db": "40.0", "digital_silence_frac": "0.5"}]
    assert song_rule.kinds(rows, rule) == ["song", "background", "background"]
    sr = 48_000

    def excess(native):
        r = fake_from(native, sr)
        return np.median([st["excess_p99_db"] for st in r["stats"]])
    t = np.arange(sr * 15) / sr
    noise = 10 ** (-50 / 20) * rng.standard_normal(len(t))
    c = excess(noise) + 6
    gapless = excess(noise + 0.3 * np.sin(2 * np.pi * 8000 * t))
    duty = excess(noise + 0.3 * np.sin(2 * np.pi * 8000 * t) * (((t * 30) % 1) < 0.3))
    assert gapless < c < duty, (gapless, c, duty)
    print(f"song rule: theta 13 dB from config.json; background metric cut-off {c:.1f} dB, a gapless "
          f"tone scores {gapless:.1f} (erased), a 30% duty song {duty:.1f} (kept)")


def fake_from(native, sr):
    t = np.arange(len(native)) / sr
    audio = np.interp(np.arange(int(len(native) / sr * pd.SR)) / pd.SR, t, native)
    return pd.featurise({"recording_id": "x"}, audio.astype(np.float32),
                        native.astype(np.float32), sr, 1, SPEC)


def test_check_config():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        pd.check_config(out, SPEC)
        pd.check_config(out, SPEC)                       # same code and settings: resumes
        run = json.loads((out / "run_config.json").read_text())
        assert run["code_sha256"] and run["ffmpeg"].startswith("ffmpeg version")
        for key, value in (("bg", "p10"), ("code_sha256", "0" * 64), ("ffmpeg", "other")):
            changed = {**run, key: value}
            (out / "run_config.json").write_text(json.dumps(changed))
            try:
                pd.check_config(out, SPEC)
            except SystemExit:
                pass
            else:
                raise AssertionError(f"resumed a folder with a different {key}")
        cfg = json.loads(pd.CONFIG.read_text())
        bad = Path(d) / "config.json"
        bad.write_text(json.dumps({**cfg, "bg": "p10"}))
        try:
            pd.check_config(Path(d) / "fresh", pd.Spec(256, 64), bad)
        except SystemExit as e:
            assert "bg" in str(e)
        else:
            raise AssertionError("ran with settings that differ from config.json")
        try:
            pd.check_config(Path(d) / "fresh", pd.Spec(512, 128))
        except SystemExit:
            pass
        else:
            raise AssertionError("ran with W/H that differ from config.json")
    print("config: resumes only with the same code hash, ffmpeg and settings; refuses "
          "settings that differ from config.json")


def test_skip_formats_match_records():
    rows = list(csv.DictReader(open(pd.RECORDS, newline="", encoding="utf-8")))
    fmts = {r["audio_format"] for r in rows if r["eligible"] == "True"}
    assert set(pd.SKIP_FORMATS) <= fmts and fmts - set(pd.SKIP_FORMATS) == {"audio/vnd.wave"}
    print("formats: skipping audio/mpeg leaves only WAV among eligible recordings")


class Server:
    """A local web server: /ok.wav serves a file; /deny, /busy and /down answer 403, 429
    and 503. It records the User-Agent of every request."""

    def __init__(self, wav_bytes):
        import http.server
        import threading
        agents = self.agents = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                agents.append(self.headers.get("User-Agent"))
                code = {"/deny": 403, "/busy": 429, "/down": 503, "/gone": 404}.get(self.path, 200)
                if code != 200:
                    self.send_error(code)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def test_server_answers_and_user_agent():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "a.wav"
        write_wav(path, 48_000, tone(48_000, 6, 3000, 0.3)[:, None])
        srv = Server(path.read_bytes())
        try:
            a, n, sr, ch, kbps = pd.decode_dual(srv.url + "/ok.wav")
            assert sr == 48_000 and len(n) == 6 * 48_000 and kbps == 768, (sr, kbps)
            assert srv.agents[-1] == pd.USER_AGENT, srv.agents
            got = {}
            for p in ("/deny", "/busy", "/down"):
                try:
                    pd.decode_dual(srv.url + p)
                except pd.Failure as f:
                    got[p] = f.reason
            assert got == {"/deny": "access_denied", "/busy": "rate_limited",
                           "/down": "server_busy"}, got
        finally:
            srv.close()
    print("server: a local download works and sends the project User-Agent; 403, 429 and 503 "
          "are named access_denied, rate_limited and server_busy")


def test_brake():
    clock = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        clock[0] += s
    b = pd.Brake(sleep=sleep, now=lambda: clock[0])
    assert b.wait() and not slept
    b.record(pd.Failure("rate_limited"))
    assert b.pause_until == 3600
    assert b.wait() and clock[0] >= 3600            # every worker waited the hour
    b.record(pd.Failure("server_busy"))
    assert b.pause_until - clock[0] == 7200         # doubles
    b.record({"ok": 1})
    assert b.brakes == 0 and b.streak == 0          # a success resets both
    for _ in range(pd.STREAK_LIMIT):
        b.record(pd.Failure("timeout"))
    assert b.streak_pauses == 1 and not b.stop_reason
    for _ in range(2 * pd.STREAK_LIMIT):
        b.record(pd.Failure("timeout"))
    assert b.stop_reason and not b.wait()           # third streak pause stops the run
    b2 = pd.Brake(sleep=sleep, now=lambda: clock[0])
    b2.record(pd.Failure("access_denied", "403 Forbidden"))
    assert b2.stop_reason.startswith("access_denied") and not b2.wait()
    b3 = pd.Brake(sleep=sleep, now=lambda: clock[0])
    b3.record(pd.Failure(pd.NOT_RUN))
    assert b3.streak == 0
    print("brake: 429/503 make every worker wait 1 h then 2 h; a success resets; 10 failures "
          "in a row pause and the third pause stops; a 403 stops at once")


def test_lock():
    with tempfile.TemporaryDirectory() as d:
        held = pd.take_lock(Path(d))
        try:
            import subprocess
            code = ("import sys; sys.path.insert(0, %r); import prepare_data as pd; "
                    "from pathlib import Path; pd.take_lock(Path(%r))" % (str(ROOT / "data"), d))
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            assert r.returncode != 0 and "already writing" in r.stderr, r.stderr
        finally:
            held.close()
    print("lock: a second process refuses to write to a folder another run holds")


def run_main(d, rows, workers=4):
    """Run prepare_data.py end to end on a records file pointing at the local server."""
    import subprocess
    cols = list(csv.DictReader(open(pd.RECORDS, newline="", encoding="utf-8")).fieldnames)
    rec = Path(d) / "records.csv"
    with open(rec, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**{c: "" for c in cols}, "eligible": "True", "audio_format": "audio/vnd.wave", **r})
    cmd = [sys.executable, str(ROOT / "data/prepare_data.py"), "--w", "256", "--h", "64",
           "--workers", str(workers), "--records", str(rec), "--out", f"{d}/out",
           "--clips", f"{d}/clips.csv", "--decoded", f"{d}/decoded.csv",
           "--failures", f"{d}/fail.csv", "--failure-log", f"{d}/flog.csv",
           # The free-disk guard (default 20 GB) reads the whole machine's disk, not this
           # tiny temp run; left on, the test fails whenever other jobs or retained pytest
           # temp dirs push free space under 20 GB.
           "--min-free-gb", "0"]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def test_full_loop():
    """23 recordings and a missing file through the real loop: shards fill in finish order,
    nothing is lost or doubled, the 404 is listed; then a 403 stops the run cleanly and a
    rerun skips nothing that was done."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "a.wav"
        write_wav(path, 96_000, tone(96_000, 12, 30_000, 0.3)[:, None])
        srv = Server(path.read_bytes())
        try:
            rows = [{"recording_id": f"XC{i}", "audio_url": f"{srv.url}/ok.wav?{i}",
                     "duration_s": "12"} for i in range(23)]
            rows.append({"recording_id": "XC404", "audio_url": f"{srv.url}/gone", "duration_s": "12"})
            r = run_main(d, rows)
            assert r.returncode == 0 and "done" in r.stdout, r.stdout + r.stderr
            clips = list(csv.DictReader(open(f"{d}/clips.csv")))
            dec = list(csv.DictReader(open(f"{d}/decoded.csv")))
            assert len(dec) == 23 and len({x["recording_id"] for x in dec}) == 23
            assert len(clips) == 23 * 2
            for k in {int(c["shard"]) for c in clips}:
                n = np.load(Path(d) / "out" / f"spec_{k:05d}.npy", mmap_mode="r").shape[0]
                assert n == sum(int(c["shard"]) == k for c in clips)
            fails = list(csv.DictReader(open(f"{d}/fail.csv")))
            assert [(f["recording_id"], f["reason"]) for f in fails] == [("XC404", "http_404")]
            assert all(x["retrieved_utc"] and x["input_kbps"] == "1536" for x in dec)
            # A 403 among new recordings stops the run; what finished is kept.
            more = [{"recording_id": f"XN{i}", "audio_url": f"{srv.url}/ok.wav?n{i}",
                     "duration_s": "12"} for i in range(6)]
            more.insert(2, {"recording_id": "XD", "audio_url": f"{srv.url}/deny", "duration_s": "12"})
            r = run_main(d, rows + more, workers=2)
            assert r.returncode != 0 and "access_denied" in r.stderr, r.stdout + r.stderr
            pd.recover(Path(d) / "out", Path(f"{d}/clips.csv"), Path(f"{d}/decoded.csv"))
            dec2 = list(csv.DictReader(open(f"{d}/decoded.csv")))
            assert len({x["recording_id"] for x in dec2}) == len(dec2) >= 23
        finally:
            srv.close()
    print("full loop: 23 recordings land once each in shards written in finish order, the 404 "
          "is listed; a 403 stops the run with every finished shard intact")


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is needed")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all passed")
