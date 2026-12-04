#!/usr/bin/env python3
"""A/B the SSD prefix tier's write volume and restores between two mlx-serve binaries.
  python3 ab_ssd.py <label> <binary> <home> [--turns 6] [--resend-only]
Starts <binary> on port 11237 with production's cache flags and its own HOME, runs a deterministic
multi-turn conversation (Anthropic messages, greedy, thinking off) whose prompt grows by ~3k tokens
of source per turn, records answers + process disk writes, and stops it. --resend-only restarts on an
existing HOME and replays the LAST turn, which must restore from the SSD and answer identically."""
import argparse, ctypes, glob, json, os, re, signal, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.expanduser("~/.mlx-serve/models/local/Qwen4-35B-A3B-MLX-Serve-8bit-ng4")
PORT = 11237
ap = argparse.ArgumentParser()
ap.add_argument("label"); ap.add_argument("binary"); ap.add_argument("home")
ap.add_argument("--turns", type=int, default=6); ap.add_argument("--resend-only", action="store_true")
ap.add_argument("--extra-turn", action="store_true", help="after the resend, one more turn on top")
A = ap.parse_args()
OUT = os.path.join(HERE, "results", f"ssd_{A.label}.json")


def rusage_written(pid):
    class RU(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    ru = RU(); ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 4, ctypes.byref(ru))
    return ru.f17


def start():
    os.makedirs(os.path.join(A.home, ".mlx-serve/logs"), exist_ok=True)
    env = dict(os.environ, HOME=A.home, MLX_SERVE_WIRED="fit", MLX_SERVE_INTERLEAVE="50:64",
               MLX_SERVE_AGENT_TOOLS_OFF="Agent,Workflow,ListAgents")
    log = open(os.path.join(A.home, "server.out"), "a")
    p = subprocess.Popen([A.binary, "--model", PACK, "--serve", "--host", "127.0.0.1", "--port", str(PORT),
                          "--max-concurrent", "6", "--max-active", "6", "--mtp-solo", "--mtp-depth", "2",
                          "--ctx-size", "131072", "--os-reserve-gib", "32", "--prefix-cache-mem", "48GB",
                          "--prefix-cache-entries", "64", "--prefix-cache-disk", "64GB", "--tokenize-cache-entries", "16",
                          "--metrics", "--timeout", "1800"], env=env, stdout=log, stderr=subprocess.STDOUT,
                         preexec_fn=lambda: __import__("resource").setrlimit(__import__("resource").RLIMIT_NOFILE, (65536, 65536)))
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return p
        except Exception:
            time.sleep(1)
    p.kill(); sys.exit("server did not come up")


def stop(p):
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()


def corpus():
    files = sorted(glob.glob(os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/src/*.zig")))
    text = "".join(open(f, errors="replace").read() for f in files[:40])
    return text


def turns(n):
    text = corpus()
    first, step = 80_000, 12_000  # ~20k tokens, then ~3k per turn
    msgs = []
    pos = 0
    for t in range(n):
        size = first if t == 0 else step
        chunk = text[pos:pos + size]; pos += size
        q = ("Here is the next part of the source.\n\n```zig\n" + chunk + "\n```\n\n"
             f"Turn {t + 1}: name three functions defined in the part above and say in one sentence what each does.")
        msgs.append(q)
    return msgs


def ask(history, user):
    body = {"model": "qwen4-35b", "max_tokens": 300, "temperature": 0, "thinking": {"type": "disabled"},
            "system": "You are a concise code reviewer.", "messages": history + [{"role": "user", "content": user}]}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/messages", json.dumps(body).encode(),
                                 {"content-type": "application/json", "x-api-key": "local", "anthropic-version": "2023-06-01"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    txt = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    return txt, r.get("usage", {}), time.time() - t


def logtail(since):
    path = os.path.join(A.home, ".mlx-serve/logs", f"mlx-serve-{PORT}.log")
    data = open(path, "rb").read().decode("utf-8", "replace")
    return data[since:], len(data)


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) and A.resend_only else {}
    users = turns(A.turns)
    p = start()
    pid = p.pid
    try:
        logpath = os.path.join(A.home, ".mlx-serve/logs", f"mlx-serve-{PORT}.log")
        mark = len(open(logpath, "rb").read()) if os.path.exists(logpath) else 0
        w0 = rusage_written(pid)
        history, answers = [], []
        if not A.resend_only:
            for u in users:
                txt, usage, dt = ask(history, u)
                answers.append(txt)
                print(f"  turn {len(answers)}: in {usage.get('input_tokens')} cached {usage.get('cache_read_input_tokens')} "
                      f"{dt:.1f}s  {txt[:70]!r}", flush=True)
                history += [{"role": "user", "content": u}, {"role": "assistant", "content": txt}]
            time.sleep(20)  # let the background writer and idle spill finish
            res["answers"] = answers
            res["written_gb"] = round((rusage_written(pid) - w0) / 1e9, 3)
        else:
            prev = res["answers"]
            for i, u in enumerate(users[:-1]):
                history += [{"role": "user", "content": u}, {"role": "assistant", "content": prev[i]}]
            txt, usage, dt = ask(history, users[-1])
            same = txt == prev[-1]
            print(f"  resend turn {len(users)}: in {usage.get('input_tokens')} cached {usage.get('cache_read_input_tokens')} "
                  f"{dt:.1f}s identical={same}", flush=True)
            res.setdefault("resends", []).append({"identical": same, "answer": txt, "usage": usage, "s": round(dt, 1)})
            if A.extra_turn:
                history += [{"role": "user", "content": users[-1]}, {"role": "assistant", "content": txt}]
                txt2, usage2, dt2 = ask(history, "Turn 7: which of those functions would you test first, and why? One sentence.")
                print(f"  extra turn: in {usage2.get('input_tokens')} cached {usage2.get('cache_read_input_tokens')} {dt2:.1f}s {txt2[:70]!r}", flush=True)
                res.setdefault("extra", []).append({"answer": txt2, "usage": usage2})
            time.sleep(15)
            res.setdefault("resend_written_gb", []).append(round((rusage_written(pid) - w0) / 1e9, 3))
        log, _ = logtail(mark)
        keys = {"persisted": r"\[disk-cache\] persisted", "restored_ssd": r"restored \d+/\d+ tokens from SSD",
                "mtp_head_restored": r"MTP head restored", "head_declined": r"MTP head restore declined",
                "spec_unusable": r"spec chunks unusable", "spec_share": r"spec share", "qsa_link": r"inherits qsa history",
                "chunk_link": r"inherits \d+ chunks", "qsa_gap": r"QsaHistoryGap|history gap", "errors": r"error|panic|failed"}
        res.setdefault("log", []).append({k: len(re.findall(v, log)) for k, v in keys.items()})
        res.setdefault("log_lines", []).append([l for l in log.splitlines() if re.search(r"disk-cache\]|MTP head|spec", l)][-40:])
        print("  log:", res["log"][-1], flush=True)
    finally:
        stop(p)
    cache = glob.glob(os.path.join(A.home, ".mlx-serve/kv-cache/*/e*"))
    files = [f for d in cache for f in os.listdir(d)]
    res["cache_files"] = {k: sum(1 for f in files if re.match(k, f)) for k in (r"c\d", r"p\d", r"q\d", r"s\d", r"spec", r"qsa")}
    res["cache_gb"] = round(sum(os.path.getsize(os.path.join(d, f)) for d in cache for f in os.listdir(d)) / 1e9, 3)
    json.dump(res, open(OUT, "w"), indent=1)
    print("  written GB:", res.get("written_gb"), res.get("resend_written_gb"), "cache files:", res["cache_files"], flush=True)


main()
