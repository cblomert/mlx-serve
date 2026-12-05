#!/usr/bin/env python3
"""SSD tier: spec writes for a batch of requests that share a long system prompt and differ only in
the last user message (the production pattern 2026-12-05: every request starts a new cache entry
from a shared prefix). Each entry's first commit (end of prefill) carries no MTP spec; the end-of-turn
commit used to rewrite the whole spec because it never looked at the entry the prefix came from.
  python3 ab_share.py <label> <binary> <home on an APFS volume> [--n 5]"""
import argparse, ctypes, glob, json, os, re, signal, subprocess, sys, time, urllib.request

PACK = os.path.expanduser("~/.mlx-serve/models/local/Qwen4-35B-A3B-MLX-Serve-8bit-ng4")
PORT = 11237
ap = argparse.ArgumentParser()
ap.add_argument("label"); ap.add_argument("binary"); ap.add_argument("home"); ap.add_argument("--n", type=int, default=5)
A = ap.parse_args()


def written(pid):
    class RU(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    ru = RU(); ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 4, ctypes.byref(ru))
    return ru.f17


os.makedirs(os.path.join(A.home, ".mlx-serve/logs"), exist_ok=True)
env = dict(os.environ, HOME=A.home, MLX_SERVE_WIRED="fit", MLX_SERVE_INTERLEAVE="50:64", MLX_SERVE_AGENT_TOOLS_OFF="Agent,Workflow,ListAgents")
p = subprocess.Popen([A.binary, "--model", PACK, "--serve", "--host", "127.0.0.1", "--port", str(PORT), "--max-concurrent", "6",
                      "--max-active", "6", "--mtp-solo", "--mtp-depth", "2", "--ctx-size", "131072", "--os-reserve-gib", "32",
                      "--prefix-cache-mem", "48GB", "--prefix-cache-entries", "64", "--prefix-cache-disk", "64GB",
                      "--tokenize-cache-entries", "16", "--metrics", "--timeout", "1800"], env=env,
                     stdout=open(os.path.join(A.home, "server.out"), "a"), stderr=subprocess.STDOUT)
try:
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception:
            time.sleep(1)
    w0 = written(p.pid)
    files = sorted(glob.glob(os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/src/*.zig")))[:40]
    system = "You review Zig code. Reference source follows.\n\n" + "".join(open(f, errors="replace").read() for f in files)[:200_000]
    # A distinct ~3k-token document per request: the prefill past the shared prefix spans whole
    # chunks, so the entry's first commit is the mid-prefill write-through (no spec), as in production.
    others = sorted(glob.glob(os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/src/*.zig")))[60:]
    docs = [open(f, errors="replace").read()[:11_000] for f in others[:A.n]]
    for i in range(A.n):
        body = {"model": "qwen4-35b", "max_tokens": 120, "temperature": 0, "thinking": {"type": "disabled"}, "system": system,
                "messages": [{"role": "user", "content": f"Item {i}: here is another file.\n\n" + docs[i] + "\n\nName one function from it and say what it does."}]}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/messages", json.dumps(body).encode(),
                                     {"content-type": "application/json", "x-api-key": "local", "anthropic-version": "2023-06-01"})
        t = time.time(); r = json.load(urllib.request.urlopen(req, timeout=1800))
        u = r.get("usage", {})
        print(f"  req {i}: in {u.get('input_tokens')} cached {u.get('cache_read_input_tokens')} {time.time() - t:.1f}s", flush=True)
        time.sleep(3)
    time.sleep(15)
    wrote = written(p.pid) - w0
finally:
    p.send_signal(signal.SIGTERM); p.wait(60)
log = open(os.path.join(A.home, ".mlx-serve/logs", f"mlx-serve-{PORT}.log"), "rb").read().decode("utf-8", "replace")
rows = re.findall(r"persisted (\d+)/(\d+) tokens[^\n]*?([\d.]+) MB, \d+ms\)[^\n]*spec ([\d.]+) MB \((\d+) kept, (\d+) linked\)", log)
for r in rows: print(f"    commit {r[0]}/{r[1]}: trunk+cp {r[2]} MB, spec {r[3]} MB ({r[4]} kept, {r[5]} linked)")
print(f"  {A.label}: process wrote {wrote / 1e9:.2f} GB; spec {sum(float(r[3]) for r in rows):.0f} MB over {len(rows)} commits; "
      f"spec share lines {len(re.findall('spec share', log))}, chunk shares {log.count('chunk share: e')}")
