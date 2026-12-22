import argparse
import io
import json
import os
import platform
import random
import re
import socket
import subprocess
import sys
import time
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import opencc
import psutil
from rapidfuzz.distance import Levenshtein
from scipy.signal import resample_poly

CC_T2S = opencc.OpenCC("t2s")
FILLERS = {"嗯", "呃", "额", "啊", "唔", "um", "uh", "er", "erm", "ah", "hmm"}


def norm_tokens(text: str, strip_fillers: bool = True) -> list[str]:
    text = CC_T2S.convert(text).lower()
    out: list[str] = []
    for m in re.finditer(r"[\u4e00-\u9fff]|[a-z0-9']+", text):
        tok = m.group(0)
        if strip_fillers and tok in FILLERS:
            continue
        out.append(tok)
    return out


def pctile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 1)


def score_eval_clips(records: list[dict], ref_key: str) -> dict:
    ed_all = n_all = ed_zh = n_zh = ed_en = n_en = 0
    for r in records:
        rt = norm_tokens(r[ref_key])
        ht = norm_tokens(r["hypothesis"])
        d = Levenshtein.distance(rt, ht)
        ed_all += d
        n_all += len(rt)
        if r.get("lang") == "en":
            ed_en += d
            n_en += len(rt)
        else:
            ed_zh += d
            n_zh += len(rt)
    all_lats = [r["latency_ms"] for r in records]
    short_lats = [r["latency_ms"] for r in records if not r.get("is_long", False) and r["dur_s"] <= 15.0]
    long_lats = [r["latency_ms"] for r in records if r.get("is_long", False) or r["dur_s"] > 25.0]
    aud = sum(r["dur_s"] for r in records)
    inf = sum(all_lats) / 1000.0
    return {
        "n": len(records),
        "ter_pct": round(ed_all * 100.0 / n_all, 2) if n_all else 0.0,
        "cer_zh_pct": round(ed_zh * 100.0 / n_zh, 2) if n_zh else None,
        "wer_en_pct": round(ed_en * 100.0 / n_en, 2) if n_en else None,
        "rtf": round(aud / inf, 2) if inf > 0 else 0.0,
        "p50_ms": pctile(all_lats, 0.50),
        "p90_ms": pctile(all_lats, 0.90),
        "short_p50_ms": pctile(short_lats, 0.50),
        "long_p50_ms": pctile(long_lats, 0.50),
        "long_max_ms": round(max(long_lats), 1) if long_lats else 0.0,
    }


def load_voxt_eval(eval_dir: Path, work_dir: Path) -> list[dict]:
    meta = json.loads((eval_dir / "clips.json").read_text(encoding="utf-8"))
    out_dir = work_dir / "voxt_eval_wavs"
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_by_id = {}
    clips = []
    for c in meta["clips"]:
        wp = eval_dir / f"{c['id']}.wav"
        with wave.open(str(wp), "rb") as w:
            dur = w.getnframes() / float(w.getframerate())
        item = {
            "id": c["id"],
            "lang": c["lang"],
            "oral": c["text"],
            "clean": c["clean"],
            "dur_s": round(dur, 3),
            "is_long": False,
            "wav": str(wp),
        }
        clips_by_id[c["id"]] = item
        clips.append(item)

    for l in meta.get("long", []):
        gap_n = int(round(float(l["gap"]) * 16000.0))
        gap_pcm = np.zeros(gap_n, dtype=np.int16)
        pcm_parts = []
        txt_parts = []
        cln_parts = []
        for idx, cid in enumerate(l["of"]):
            if idx > 0:
                pcm_parts.append(gap_pcm)
            sub = clips_by_id[cid]
            with wave.open(sub["wav"], "rb") as w:
                arr = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            pcm_parts.append(arr)
            txt_parts.append(sub["oral"])
            cln_parts.append(sub["clean"])
        joined = np.concatenate(pcm_parts)
        jpath = out_dir / f"{l['id']}.wav"
        with wave.open(str(jpath), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(joined.tobytes())
        clips.append(
            {
                "id": l["id"],
                "lang": l["lang"],
                "oral": " ".join(txt_parts),
                "clean": " ".join(cln_parts),
                "dur_s": round(len(joined) / 16000.0, 3),
                "is_long": True,
                "wav": str(jpath),
            }
        )
    return clips


def load_aasr_split(work_dir: Path, full: bool = False) -> tuple[list[dict], list[dict]]:
    rev = "802577d4ee1424653b0152e9e37b7b4a1fa5efbf"
    base_url = f"https://huggingface.co/datasets/Andrew0425/AASR-Bench/resolve/{rev}"
    aasr_dir = work_dir / ("aasr_917" if full else "aasr_150")
    (aasr_dir / "raw").mkdir(parents=True, exist_ok=True)
    (aasr_dir / "wav16").mkdir(parents=True, exist_ok=True)

    limits = httpx.Limits(max_connections=32, max_keepalive_connections=32)
    with httpx.Client(timeout=60.0, follow_redirects=True, limits=limits) as cli:
        bm_path = aasr_dir / "benchmark.jsonl"
        if not bm_path.exists():
            r = cli.get(f"{base_url}/data/benchmark.jsonl")
            r.raise_for_status()
            bm_path.write_bytes(r.content)
        all_recs = [json.loads(l) for l in bm_path.read_text(encoding="utf-8").splitlines() if l.strip()]

        rng = random.Random(20261126)
        by_ls = defaultdict(list)
        for rec in all_recs:
            by_ls[(rec["language"], rec["scene"])].append(rec)

        def pick(lang: str, target_n: int) -> list[dict]:
            groups = [(sc, xs[:]) for (lg, sc), xs in sorted(by_ls.items()) if lg == lang]
            tot = sum(len(xs) for _, xs in groups)
            chosen, rem = [], []
            for sc, xs in groups:
                rng.shuffle(xs)
                exact = len(xs) * target_n / tot
                k = int(exact)
                chosen.extend(xs[:k])
                rem.append((exact - k, xs[k:]))
            need = target_n - len(chosen)
            rem.sort(key=lambda x: -x[0])
            for _, xs in rem:
                if need <= 0:
                    break
                if xs:
                    chosen.append(xs[0])
                    need -= 1
            return chosen

        e150 = pick("zh", 83) + pick("en", 67)
        e150_ids = {rec["source_record_id"] for rec in e150}
        target_recs = all_recs if full else e150

        def fetch_and_resample(rec: dict) -> dict:
            raw_p = aasr_dir / "raw" / Path(rec["audio"]).name
            w16_p = aasr_dir / "wav16" / Path(rec["audio"]).name
            if not w16_p.exists():
                if not raw_p.exists():
                    url = f"{base_url}/data/{rec['audio']}"
                    for _ in range(3):
                        try:
                            resp = cli.get(url)
                            if resp.status_code == 200 and len(resp.content) > 1000:
                                raw_p.write_bytes(resp.content)
                                break
                        except Exception:
                            time.sleep(0.4)
                with wave.open(str(raw_p), "rb") as w:
                    sr = w.getframerate()
                    pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                if sr != 16000:
                    pcm16 = resample_poly(pcm, 2, 3) if sr == 24000 else resample_poly(pcm, 16000, sr)
                else:
                    pcm16 = pcm
                i16 = np.clip(pcm16 * 32767.0, -32768, 32767).astype(np.int16)
                with wave.open(str(w16_p), "wb") as wo:
                    wo.setnchannels(1)
                    wo.setsampwidth(2)
                    wo.setframerate(16000)
                    wo.writeframes(i16.tobytes())
            with wave.open(str(w16_p), "rb") as w:
                dur = w.getnframes() / float(w.getframerate())
            return {
                "id": rec["source_record_id"],
                "lang": rec["language"],
                "scene": rec["scene"],
                "oral": rec["oral"],
                "clean": rec["clean"],
                "dur_s": round(dur, 3),
                "is_long": dur > 25.0,
                "in_150": rec["source_record_id"] in e150_ids,
                "wav": str(w16_p),
            }

        with ThreadPoolExecutor(max_workers=20) as ex:
            loaded = list(ex.map(fetch_and_resample, target_recs))
        return loaded, [x for x in loaded if x["in_150"]]


def run_server_suite(
    tag: str,
    server_exe: Path,
    model_dir: Path,
    vad_path: Path,
    extra_args: list[str],
    voxt_clips: list[dict],
    aasr_clips: list[dict],
    threads: int = 4,
) -> dict:
    cmd = [
        str(server_exe),
        "--supervised",
        "--host", "127.0.0.1",
        "--port", "0",
        "--model-directory", str(model_dir),
        "--vad-model", str(vad_path),
        "--threads", str(threads),
        "--no-itn",
    ] + extra_args

    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ready_line = proc.stdout.readline()
    load_s = round(time.monotonic() - t0, 3)
    if not ready_line:
        raise RuntimeError(f"{tag} failed to start rc={proc.poll()} stderr={proc.stderr.read()}")
    ev = json.loads(ready_line)
    assert ev["event"] == "ready", ev
    base = f"http://{ev['host']}:{ev['port']}"
    ps = psutil.Process(proc.pid)
    peak_rss = ps.memory_info().rss

    client = httpx.Client(timeout=120.0, trust_env=False)
    try:
        hr = client.get(f"{base}/health")
        assert hr.status_code == 200 and hr.json()["status"] == "healthy", hr.text
        mr = client.get(f"{base}/v1/models")
        assert mr.status_code == 200, mr.text
        vr = client.post(
            f"{base}/v1/vad/speech_timestamps",
            files={"file": ("s.wav", Path(voxt_clips[0]["wav"]).read_bytes(), "audio/wav")},
        )
        assert vr.status_code == 200 and len(vr.json()["timestamps"]) >= 1, vr.text
        sr = client.post(
            f"{base}/v1/audio/transcriptions",
            files={"file": ("s.wav", Path(voxt_clips[0]["wav"]).read_bytes(), "audio/wav")},
            data={"stream": "true"},
        )
        assert sr.status_code == 200 and "transcript.text.done" in sr.text and "[DONE]" in sr.text, sr.text

        for wc in (voxt_clips[0], voxt_clips[6]):
            client.post(
                f"{base}/v1/audio/transcriptions",
                files={"file": ("w.wav", Path(wc["wav"]).read_bytes(), "audio/wav")},
            ).raise_for_status()

        def run_set(label: str, clips: list[dict]) -> list[dict]:
            nonlocal peak_rss
            recs = []
            for i, c in enumerate(clips, 1):
                wb = Path(c["wav"]).read_bytes()
                t1 = time.monotonic()
                r = client.post(
                    f"{base}/v1/audio/transcriptions",
                    files={"file": ("a.wav", wb, "audio/wav")},
                )
                r.raise_for_status()
                dt = round((time.monotonic() - t1) * 1000.0, 2)
                if i % 20 == 0 or i == len(clips):
                    rss = ps.memory_info().rss
                    if rss > peak_rss:
                        peak_rss = rss
                recs.append({**c, "hypothesis": r.json()["text"], "latency_ms": dt})
                if len(clips) > 50 and (i % 150 == 0 or i == len(clips)):
                    print(f"  [{tag}/{label}] {i}/{len(clips)} done", flush=True)
            return recs

        v_recs = run_set("voxt", voxt_clips) if voxt_clips else []
        a_recs = run_set("aasr", aasr_clips)
    finally:
        client.close()
        try:
            proc.stdin.write('{"command":"shutdown"}\n')
            proc.stdin.flush()
            stop_line = proc.stdout.readline()
            proc.wait(timeout=5)
            assert "stopped" in stop_line, stop_line
        except Exception:
            proc.kill()

    out = {
        "tag": tag,
        "threads": threads,
        "load_s": load_s,
        "peak_rss_mib": round(peak_rss / 1048576.0, 1),
        "aasr_bench": score_eval_clips(a_recs, "oral"),
    }
    if v_recs:
        out["voxt_eval_31"] = score_eval_clips(v_recs, "oral")
    if len(a_recs) > 150:
        out["aasr_bench_150"] = score_eval_clips([r for r in a_recs if r.get("in_150")], "oral")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--xasr-dir", required=True)
    ap.add_argument("--opt-encoder", required=True)
    ap.add_argument("--vad-path", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--aasr-full", action="store_true")
    ap.add_argument("--funasr-dir", default="")
    ap.add_argument("--out-json", default="win_bench_results.json")
    args = ap.parse_args()

    work = Path(args.work_dir)
    voxt_clips = load_voxt_eval(Path(args.repo_root) / "Voxt" / "testdata" / "eval", work)
    aasr_clips, e150_clips = load_aasr_split(work, full=args.aasr_full)
    print(f"SYSTEM: {platform.platform()} machine={platform.machine()} cpus={os.cpu_count()} mem_gb={round(psutil.virtual_memory().total/1e9, 1)}")
    print(f"CORPUS: voxt_eval={len(voxt_clips)} aasr_main={len(aasr_clips)} aasr_150={len(e150_clips)}", flush=True)

    results = {}
    for tag, extra in [
        ("win_xasr_baseline_t4", ["--no-direct", "--vad-short"]),
        ("win_xasr_optimized_t4", ["--encoder", args.opt_encoder]),
    ]:
        r = run_server_suite(
            tag, Path(args.server_exe), Path(args.xasr_dir), Path(args.vad_path), extra,
            [] if args.aasr_full else voxt_clips, aasr_clips, threads=4,
        )
        results[tag] = r
        print(f"WIN_BENCH {tag}: {json.dumps(r, ensure_ascii=False)}", flush=True)

    if args.funasr_dir and Path(args.funasr_dir).exists():
        rf = run_server_suite(
            "win_funasr_nano_150_t4", Path(args.server_exe), Path(args.funasr_dir), Path(args.vad_path),
            ["--model-kind", "funasr_nano", "--vad-bypass-max-s", "14.0", "--vad-chunk-max-s", "12.0"],
            [], e150_clips, threads=4,
        )
        results["win_funasr_nano_150_t4"] = rf
        print(f"WIN_BENCH win_funasr_nano_150_t4: {json.dumps(rf, ensure_ascii=False)}", flush=True)

    Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
