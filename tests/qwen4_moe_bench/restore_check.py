#!/usr/bin/env python3
"""Is an SSD-restored prefix the same state as a computed one? Same binary, same HOME, two server
lifetimes. Pass 1 computes a ~30k-token prefix cold (it persists), pass 2 restarts (RAM empty) and
restores it from the SSD. Each pass sends the prefix + 8 different suffixes for top-20 next-token
logprobs, plus a question about a fact planted ~24k tokens before the end.
  python3 restore_check.py <binary> <home>"""
import glob, json, math, os, re, signal, subprocess, sys, time, urllib.request

PACK = os.path.expanduser("~/.mlx-serve/models/local/Qwen4-35B-A3B-MLX-Serve-8bit-ng4")
PORT = 11237
BIN, HOME = sys.argv[1], sys.argv[2]


def start(cache_args=("--prefix-cache-mem", "48GB", "--prefix-cache-entries", "64", "--prefix-cache-disk", "64GB")):
    os.makedirs(os.path.join(HOME, ".mlx-serve/logs"), exist_ok=True)
    env = dict(os.environ, HOME=HOME, MLX_SERVE_WIRED="fit", MLX_SERVE_INTERLEAVE="50:64")
    p = subprocess.Popen([BIN, "--model", PACK, "--serve", "--host", "127.0.0.1", "--port", str(PORT), "--max-concurrent", "6",
                          "--max-active", "6", "--mtp-solo", "--mtp-depth", "2", "--ctx-size", "131072", "--os-reserve-gib", "32",
                          *cache_args, "--metrics", "--timeout", "1800"], env=env, stdout=open(os.path.join(HOME, "server.out"), "a"),
                         stderr=subprocess.STDOUT)
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); return p
        except Exception:
            time.sleep(1)
    p.kill(); sys.exit("no server")


def comp(prompt, max_tokens=1, logprobs=20):
    body = {"model": "x", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "logprobs": logprobs}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    c = r["choices"][0]
    top = (c.get("logprobs") or {}).get("top_logprobs") or [{}]
    return c.get("text", ""), top[0], r.get("usage", {})


files = sorted(glob.glob(os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/src/*.zig")))[40:80]
text = "".join(open(f, errors="replace").read() for f in files)[:120_000]
cut = int(len(text) * 0.2)
prefix = text[:cut] + "\n// NOTE: the release codename for the indexer rewrite is VIOLET-KESTREL-42.\n" + text[cut:]
suffixes = [f"\n\n// Section {i}: the next function in this file is named" for i in range(8)]
needle = "\n\nQuestion: according to the NOTE above, what is the release codename for the indexer rewrite?\nAnswer:"
passes = []
for pas in (1, 2):
    p = start()
    try:
        logp = os.path.join(HOME, ".mlx-serve/logs", f"mlx-serve-{PORT}.log")
        mark = os.path.getsize(logp) if os.path.exists(logp) else 0
        tops = []
        for i, sfx in enumerate(suffixes):
            _, top, u = comp(prefix + sfx)
            tops.append(top)
            if i == 0:
                print(f"pass {pas}: prompt {u.get('prompt_tokens')} tokens", flush=True)
        if pas == 1:
            # Round 2 from the RAM checkpoint the SSD copy is taken from: the like-for-like baseline.
            time.sleep(5)
            warm = [comp(prefix + sfx)[1] for sfx in suffixes]
        ans, _, _ = comp(prefix + needle, max_tokens=16, logprobs=0)
        time.sleep(10)
        log = open(logp, "rb").read()[mark:].decode("utf-8", "replace")
        restored = re.findall(r"restored \d+/\d+ tokens from SSD[^\n]*", log)
        print(f"pass {pas}: needle answer {ans.strip()[:60]!r}  ssd restores: {restored[:2]}", flush=True)
        passes.append({"tops": tops, "needle": ans, "restored": restored, "warm": warm if pas == 1 else None})
    finally:
        p.send_signal(signal.SIGTERM); p.wait(60)

def cmp(xs, ys, label):
    kls, agree = [], 0
    for a, b in zip(xs, ys):
        floor = min(b.values()) if b else -30
        kls.append(max(0.0, sum(math.exp(lp) * (lp - b.get(t, floor)) for t, lp in a.items())))
        agree += (max(a, key=a.get) == max(b, key=b.get))
    print(f"{label}: KL per suffix {[round(k, 5) for k in kls]}  top-1 agree {agree}/{len(kls)}", flush=True)


cmp(passes[0]["tops"], passes[0]["warm"], "pass 1 cold/first-round vs pass 1 RAM checkpoint (path noise)")
cmp(passes[0]["warm"], passes[1]["tops"], "pass 1 RAM checkpoint vs pass 2 SSD restore (restore fidelity)")
if "--cold-baseline" in sys.argv:
    # Every suffix prefilled from token 0 with the prefix cache off: the reference both restore
    # paths are judged against (a restore continues from a checkpoint, so its prefill is split
    # differently from a cold one and bf16 rounding differs at the ulp level).
    p = start(("--prefix-cache-entries", "0", "--prefix-cache-disk", "off"))
    try:
        cold = [comp(prefix + sfx)[1] for sfx in suffixes]
    finally:
        p.send_signal(signal.SIGTERM); p.wait(60)
    cmp(cold, passes[0]["warm"], "fully cold vs RAM restore @39011")
    cmp(cold, passes[1]["tops"], "fully cold vs SSD restore @39020")
json.dump(passes, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "restore_check_last.json"), "w"))
print("needle both correct:", all("VIOLET-KESTREL-42" in x["needle"] for x in passes))
