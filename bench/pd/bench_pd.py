#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PD 分离前后对比压测（纯标准库）。
用法: python3 bench_pd.py <base_url> <model> [tag]
"""
import json
import sys
import threading
import time
import urllib.request
from statistics import mean

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "deepseek-v4.1-flash"
TAG = sys.argv[3] if len(sys.argv) > 3 else "run"
KEY = sys.argv[4] if len(sys.argv) > 4 else None
TARGET_TOKENS = int(sys.argv[5]) if len(sys.argv) > 5 else 30000
CONCURRENT_LONGS = int(sys.argv[6]) if len(sys.argv) > 6 else 1


def post(path, payload, timeout=900):
    body = json.dumps(payload).encode()
    hdr = {"Content-Type": "application/json"}
    if KEY:
        hdr["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(BASE + path, data=body, headers=hdr)
    return urllib.request.urlopen(req, timeout=timeout)


def tokenize(text):
    try:
        r = post("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False}, timeout=120)
        return json.loads(r.read())["count"]
    except Exception as exc:  # noqa: BLE001
        print("  (tokenize failed: %s, using heuristic)" % exc)
        return int(len(text) / 2.0)


def chat(prompt, max_tokens=32):
    """返回 (ttft, total, completion_tokens)。"""
    t0 = time.time()
    r = post("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    })
    ttft = None
    for line in r:
        if ttft is None and line.startswith(b"data:") and b'"content"' in line:
            ttft = time.time() - t0
    total = time.time() - t0
    return (ttft if ttft else total), total


def build_prompt(target_tokens):
    """构造约 target_tokens 的中文文本（中文约 1.7 字/token，实测校准）。"""
    chunk = "量子计算利用叠加与纠缠特性，在特定问题上具有指数级加速潜力。"
    # 实测 20000 字 ≈ 11334 token
    chars = int(target_tokens * 20000 / 11334)
    n = max(1, chars // len(chunk))
    text = "请阅读下面的技术材料，然后用一句话概括核心结论。\n" + chunk * n
    return text


def run_short(n, label):
    out = []
    p = "请用一句话解释什么是张量并行。"
    for _ in range(n):
        ttft, total = chat(p, max_tokens=32)
        out.append(ttft)
        print("    %s ttft=%.2fs total=%.2fs" % (label, ttft, total))
    return out


def main():
    print("== target: %s model=%s tag=%s ==" % (BASE, MODEL, TAG))
    long_text = build_prompt(TARGET_TOKENS)
    ntok = tokenize(long_text)
    print("  long prompt tokens = %d, concurrent longs = %d" % (ntok, CONCURRENT_LONGS))

    print("[1] 空闲期短请求 x3")
    idle = run_short(3, "idle")
    print("  idle TTFT mean = %.2fs" % mean(idle))

    print("[2] 并发：%d 个长请求 + 期间 3 个短请求" % CONCURRENT_LONGS)
    holders = [{} for _ in range(CONCURRENT_LONGS)]

    def long_job(idx):
        holders[idx]["r"] = chat(long_text, max_tokens=64)

    threads = [threading.Thread(target=long_job, args=(i,))
               for i in range(CONCURRENT_LONGS)]
    for t in threads:
        t.start()
    time.sleep(0.3)
    loaded = run_short(3, "loaded")
    for t in threads:
        t.join()
    lts = [h["r"][0] for h in holders]
    ltots = [h["r"][1] for h in holders]
    print("  long TTFT list = %s" % ["%.2f" % x for x in lts])
    print("  long total list = %s" % ["%.2f" % x for x in ltots])
    print("  loaded TTFT mean = %.2fs (idle %.2fs, 放大 %.1fx)"
          % (mean(loaded), mean(idle), mean(loaded) / max(mean(idle), 1e-6)))

    print("[3] 长请求串行 x2（单独测 prefill 成本）")
    longs = []
    for _ in range(2):
        ttft, total = chat(long_text, max_tokens=64)
        longs.append(ttft)
        print("    long ttft=%.2fs total=%.2fs" % (ttft, total))

    print("\nSUMMARY %s | long_tokens=%d idle_ttft=%.2f loaded_ttft=%.2f long_ttft=%.2f"
          % (TAG, ntok, mean(idle), mean(loaded), mean(longs)))


if __name__ == "__main__":
    main()
