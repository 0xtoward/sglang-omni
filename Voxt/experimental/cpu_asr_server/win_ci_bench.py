import argparse
import base64
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import opencc
import psutil
from rapidfuzz.distance import Levenshtein


def pctile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 1)


def score_records(records: list[dict], tokens_fn) -> dict:
    cc = opencc.OpenCC("t2s")
    groups = {
        "wer_en": lambda r: r["lang"] == "en" and r["stratum"] not in ("silence", "noise"),
        "cer_zh": lambda r: r["lang"] == "zh",
        "zh_numbers": lambda r: r["stratum"] == "zh_numbers",
        "mer_mixed": lambda r: r["stratum"] == "mixed",
    }
    out = {}
    for gname, fn in groups.items():
        ed = tot = 0
        for r in records:
            if not fn(r):
                continue
            lang = "en" if r["lang"] == "en" else "zh"
            ref = cc.convert(r["reference"]) if lang != "en" else r["reference"]
            hyp = cc.convert(r["hypothesis"]) if lang != "en" else r["hypothesis"]
            rt = tokens_fn(ref, lang)
            ht = tokens_fn(hyp, lang)
            ed += Levenshtein.distance(rt, ht)
            tot += len(rt)
        out[gname] = round(ed * 100.0 / tot, 2) if tot else None

    hall = sum(
        1
        for r in records
        if r["stratum"] in ("silence", "noise") and any(c.isalnum() for c in r["hypothesis"])
    )
    all_lats = [r["latency_ms"] for r in records]
    short_lats = [r["latency_ms"] for r in records if r["stratum"] in ("en_short", "zh_short")]
    long_lats = [r["latency_ms"] for r in records if r["stratum"] in ("en_long", "zh_long")]
    aud = sum(r["duration"] for r in records)
    inf = sum(all_lats) / 1000.0
    out.update(
        {
            "hallucinations_8": hall,
            "rtf": round(aud / inf, 2) if inf > 0 else 0.0,
            "short_p50_ms": pctile(short_lats, 0.50),
            "short_p90_ms": pctile(short_lats, 0.90),
            "long_p50_ms": pctile(long_lats, 0.50),
            "long_max_ms": round(max(long_lats), 1) if long_lats else 0.0,
            "n": len(records),
        }
    )
    return out


def test_supervised_and_bench(
    server_exe: Path,
    model_dir: Path,
    vad_path: Path,
    clips: list[dict],
    tokens_fn,
    threads: int,
    itn: bool,
) -> dict:
    cmd = [
        str(server_exe),
        "--supervised",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--model-directory",
        str(model_dir),
        "--vad-model",
        str(vad_path),
        "--threads",
        str(threads),
    ]
    if not itn:
        cmd.append("--no-itn")

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    ready_line = proc.stdout.readline()
    load_s = round(time.monotonic() - t0, 3)
    if not ready_line:
        raise RuntimeError(f"server failed to start rc={proc.poll()} stderr={proc.stderr.read()}")
    ev = json.loads(ready_line)
    assert ev["event"] == "ready", ev
    base = f"http://{ev['host']}:{ev['port']}"
    ps = psutil.Process(proc.pid)
    peak_rss = ps.memory_info().rss

    client = httpx.Client(timeout=120.0, trust_env=False)
    try:
        # 1. Verify /health, /v1/models, /v1/vad/speech_timestamps, SSE stream=true
        hr = client.get(f"{base}/health")
        assert hr.status_code == 200 and hr.json()["status"] == "healthy", hr.text
        mr = client.get(f"{base}/v1/models")
        assert mr.status_code == 200, mr.text
        vr = client.post(
            f"{base}/v1/vad/speech_timestamps",
            files={"file": ("s.wav", Path(clips[0]["wav"]).read_bytes(), "audio/wav")},
        )
        assert vr.status_code == 200 and len(vr.json()["timestamps"]) >= 1, vr.text
        sr = client.post(
            f"{base}/v1/audio/transcriptions",
            files={"file": ("s.wav", Path(clips[0]["wav"]).read_bytes(), "audio/wav")},
            data={"stream": "true"},
        )
        assert sr.status_code == 200 and "transcript.text.done" in sr.text and "[DONE]" in sr.text, sr.text

        # Warmup 2 clips
        for wc in (clips[0], clips[152]):
            client.post(
                f"{base}/v1/audio/transcriptions",
                files={"file": ("w.wav", Path(wc["wav"]).read_bytes(), "audio/wav")},
            ).raise_for_status()

        # 2. Full corpus HTTP benchmark
        records = []
        for c in clips:
            wav_bytes = Path(c["wav"]).read_bytes()
            t1 = time.monotonic()
            r = client.post(
                f"{base}/v1/audio/transcriptions",
                files={"file": ("a.wav", wav_bytes, "audio/wav")},
            )
            r.raise_for_status()
            dt = round((time.monotonic() - t1) * 1000.0, 1)
            rss = ps.memory_info().rss
            if rss > peak_rss:
                peak_rss = rss
            records.append(
                {
                    "id": c["id"],
                    "stratum": c["stratum"],
                    "lang": c["lang"],
                    "duration": c["duration"],
                    "reference": c["reference"],
                    "hypothesis": r.json()["text"],
                    "latency_ms": dt,
                }
            )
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

    res = score_records(records, tokens_fn)
    res["threads"] = threads
    res["itn"] = itn
    res["load_s"] = load_s
    res["peak_rss_mib"] = round(peak_rss / 1048576.0, 1)
    return res


def bench_llama_subset(
    llama_server_exe: Path,
    model_path: Path,
    mmproj_path: Path,
    clips: list[dict],
    tokens_fn,
    threads: int = 4,
) -> dict:
    # Balanced 48-clip subset across all strata for fast 4-vCPU x86_64 measurement
    quotas = {
        "en_short": 8,
        "en_mid": 4,
        "zh_short": 8,
        "zh_mid": 4,
        "zh_numbers": 8,
        "mixed": 8,
        "snr10_en": 2,
        "snr10_zh": 2,
        "silence": 2,
        "noise": 2,
    }
    counts = {k: 0 for k in quotas}
    sub = []
    for c in clips:
        st = c["stratum"]
        if st in quotas and counts[st] < quotas[st]:
            sub.append(c)
            counts[st] += 1

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [
            str(llama_server_exe),
            "-m",
            str(model_path),
            "--mmproj",
            str(mmproj_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "0",
            "--no-mmproj-offload",
            "-t",
            str(threads),
            "-c",
            "4096",
            "--no-warmup",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = httpx.Client(timeout=120.0, trust_env=False)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={proc.returncode}")
            try:
                if client.get(f"{base}/health", timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)
        load_s = round(time.monotonic() - t0, 3)
        ps = psutil.Process(proc.pid)
        peak_rss = ps.memory_info().rss

        # warmup
        for wc in (sub[0], sub[8]):
            b64 = base64.b64encode(Path(wc["wav"]).read_bytes()).decode("ascii")
            client.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": "qwen3-asr",
                    "temperature": 0,
                    "max_tokens": 256,
                    "messages": [
                        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]}
                    ],
                },
            ).raise_for_status()

        records = []
        for c in sub:
            b64 = base64.b64encode(Path(c["wav"]).read_bytes()).decode("ascii")
            t1 = time.monotonic()
            r = client.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": "qwen3-asr",
                    "temperature": 0,
                    "max_tokens": 512,
                    "messages": [
                        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]}
                    ],
                },
            )
            r.raise_for_status()
            dt = round((time.monotonic() - t1) * 1000.0, 1)
            rss = ps.memory_info().rss
            if rss > peak_rss:
                peak_rss = rss
            records.append({**c, "hypothesis": r.json()["choices"][0]["message"]["content"].strip(), "latency_ms": dt})
    finally:
        client.close()
        proc.terminate()
        proc.wait(timeout=5)

    res = score_records(records, tokens_fn)
    res["threads"] = threads
    res["load_s"] = load_s
    res["peak_rss_mib"] = round(peak_rss / 1048576.0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--xasr-dir", required=True)
    ap.add_argument("--vad-path", required=True)
    ap.add_argument("--corpus-root", required=True)
    ap.add_argument("--llama-server", default="")
    ap.add_argument("--llama-model", default="")
    ap.add_argument("--llama-mmproj", default="")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.repo_root) / "sglang_omni_mlx" / "native" / "ci"))
    from transcript_tokens import tokens as tokens_fn

    cdir = Path(args.corpus_root) / "corpus" / "v1"
    clips = [json.loads(l) for l in (cdir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for c in clips:
        c["wav"] = str(cdir / "clips" / f"{c['id']}.wav")

    print(f"SYSTEM: {platform.platform()} machine={platform.machine()} cpus={os.cpu_count()} mem_gb={round(psutil.virtual_memory().total/1e9, 1)}")
    results = {}
    for th, itn in [(4, False), (4, True), (2, True)]:
        key = f"cpp_xasr_t{th}_{'itn' if itn else 'raw'}"
        r = test_supervised_and_bench(
            Path(args.server_exe), Path(args.xasr_dir), Path(args.vad_path), clips, tokens_fn, th, itn
        )
        results[key] = r
        print(f"WIN_BENCH {key}: {json.dumps(r, ensure_ascii=False)}")

    if args.llama_server and Path(args.llama_server).exists():
        lr = bench_llama_subset(
            Path(args.llama_server), Path(args.llama_model), Path(args.llama_mmproj), clips, tokens_fn, 4
        )
        results["llama_qwen3asr_06b_q4_48"] = lr
        print(f"WIN_BENCH llama_0.6b_48: {json.dumps(lr, ensure_ascii=False)}")

    Path("win_bench_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
