#!/usr/bin/env python3
"""Dump the state a COLD prefill reaches at exactly N tokens of restore_check.py's prompt, for a
tensor-by-tensor diff against an SSD-restore dump at the same position.
  MLX_SERVE_DUMP_RESTORE=<dir> python3 cold_dump.py <binary> <fresh home> <N>"""
import glob, json, os, signal, subprocess, sys, time, urllib.request

PACK = os.path.expanduser("~/.mlx-serve/models/local/Qwen4-35B-A3B-MLX-Serve-8bit-ng4")
PORT = 11237
BIN, HOME, N = sys.argv[1], sys.argv[2], int(sys.argv[3])

files = sorted(glob.glob(os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/src/*.zig")))[40:80]
text = "".join(open(f, errors="replace").read() for f in files)[:120_000]
cut = int(len(text) * 0.2)
prefix = text[:cut] + "\n// NOTE: the release codename for the indexer rewrite is VIOLET-KESTREL-42.\n" + text[cut:]
full = prefix + "\n\n// Section 0: the next function in this file is named"


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


os.makedirs(os.path.join(HOME, ".mlx-serve/logs"), exist_ok=True)
env = dict(os.environ, HOME=HOME, MLX_SERVE_WIRED="fit", MLX_SERVE_INTERLEAVE="50:64")
p = subprocess.Popen([BIN, "--model", PACK, "--serve", "--host", "127.0.0.1", "--port", str(PORT), "--max-concurrent", "6",
                      "--max-active", "6", "--mtp-solo", "--mtp-depth", "2", "--ctx-size", "131072", "--os-reserve-gib", "32",
                      "--prefix-cache-mem", "48GB", "--prefix-cache-entries", "64", "--prefix-cache-disk", "64GB",
                      "--metrics", "--timeout", "1800"], env=env, stdout=open(os.path.join(HOME, "server.out"), "a"),
                     stderr=subprocess.STDOUT)
try:
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception:
            time.sleep(1)
    tk = post("/tokenize", {"content": full})
    ids = tk.get("tokens") or tk.get("ids") or tk.get("token_ids")
    print("full prompt tokens:", len(ids))
    head = post("/detokenize", {"tokens": ids[:N]})
    htxt = head.get("text") or head.get("content")
    ids2 = post("/tokenize", {"content": htxt})
    ids2 = ids2.get("tokens") or ids2.get("ids") or ids2.get("token_ids")
    print("round trip exact:", ids2 == ids[:N], len(ids2))
    r = post("/v1/completions", {"model": "x", "prompt": htxt, "max_tokens": 1, "temperature": 0})
    print("usage:", r.get("usage"))
finally:
    p.send_signal(signal.SIGTERM); p.wait(60)
