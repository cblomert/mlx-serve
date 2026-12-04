#!/usr/bin/env python3
"""Benchmark one Qwen4-35B-A3B mlx-serve pack on a side instance next to production.

  python3 bench.py <pack dir> <label> [--skip-start] [--needle 131072,...] [--only perf,quality,tools,image,needle]

Starts serve-test.sh (port 11236), waits for health + n-gram warm, runs the tests, stops the
server, writes results/<label>.json. Timings come from the side instance's own usage log
(prefill_ms / decode_ms / prompt / cached / gen per request), MTP acceptance from its
[spec-stats] log lines. A memory guard kills the side instance (never production) as soon as
macOS reports memory pressure (kern.memorystatus_vm_pressure_level >= 2).
"""
import argparse, base64, glob, io, json, os, random, re, signal, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", "11236"))
BASE = f"http://127.0.0.1:{PORT}"
TEST_HOME = os.path.expanduser("~/.local/share/qwen35-test")
USAGE_GLOB = TEST_HOME + "/.mlx-serve/usage/usage-*.jsonl"
CORPUS_DIRS = [os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/src")]
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


# ------------------------------------------------------------------ helpers
def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", "x-api-key": "test",
                                          "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def health():
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def usage_rows():
    rows = []
    for f in sorted(glob.glob(USAGE_GLOB)):
        for line in open(f, errors="replace"):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def pressure_level():
    out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout
    return int(out.strip() or 1)


def vm_snapshot():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    d = {}
    for l in out.splitlines()[1:]:
        k, _, v = l.partition(":")
        v = v.strip().rstrip(".")
        if v.isdigit():
            d[k.strip()] = int(v) * 16384 / 1e9
    return {"free": d.get("Pages free", 0), "inactive": d.get("Pages inactive", 0),
            "compressed": d.get("Pages occupied by compressor", 0), "wired": d.get("Pages wired down", 0)}


def footprint(pid):
    import ctypes
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    class RU(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [("f%d" % i, ctypes.c_uint64) for i in range(40)]
    ru = RU()
    return ru.f7 / 1e9 if libc.proc_pid_rusage(pid, 2, ctypes.byref(ru)) == 0 else 0.0


def prod_pid():
    out = subprocess.run("launchctl print gui/%d/com.zerodebug.qwen-serve | awk '/^\\tpid =/{print $3}'" % os.getuid(),
                         shell=True, capture_output=True, text=True).stdout.strip()
    return int(out or 0)


class Guard(threading.Thread):
    """Samples memory every 2 s; kills the side instance on memory pressure."""

    def __init__(self, proc):
        super().__init__(daemon=True)
        self.proc, self.stop_flag, self.tripped = proc, False, None
        self.peak = {"test_gb": 0.0, "prod_gb": 0.0, "compressed_gb": 0.0, "min_free_inactive_gb": 1e9,
                     "prod_busy_samples": 0, "samples": 0}

    def run(self):
        pp = prod_pid()
        while not self.stop_flag and self.proc.poll() is None:
            lvl = pressure_level()
            vm = vm_snapshot()
            self.peak["test_gb"] = max(self.peak["test_gb"], footprint(self.proc.pid))
            if pp:
                self.peak["prod_gb"] = max(self.peak["prod_gb"], footprint(pp))
            self.peak["compressed_gb"] = max(self.peak["compressed_gb"], vm["compressed"])
            self.peak["min_free_inactive_gb"] = min(self.peak["min_free_inactive_gb"], vm["free"] + vm["inactive"])
            self.peak["samples"] += 1
            try:
                with urllib.request.urlopen("http://127.0.0.1:11234/metrics", timeout=3) as r:
                    m = r.read().decode()
                if re.search(r"^vllm:num_requests_running ([1-9]\d*)", m, re.M):
                    self.peak["prod_busy_samples"] += 1
            except Exception:
                pass
            if lvl >= 2:
                self.tripped = f"memory pressure level {lvl} at {time.strftime('%H:%M:%S')}: killed the side instance"
                print("!!! " + self.tripped, flush=True)
                self.proc.send_signal(signal.SIGKILL)
                return
            time.sleep(2)


# ------------------------------------------------------------------ server lifecycle
def start(pack, log_path, extra=()):
    if health():
        raise SystemExit(f"something already answers on {BASE}")
    logf = open(log_path, "a")
    logf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start {pack}\n")
    logf.flush()
    proc = subprocess.Popen([os.path.join(HERE, "serve-test.sh"), pack, *extra], stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)
    t0 = time.time()
    while not health():
        if proc.poll() is not None:
            raise SystemExit(f"server exited with {proc.returncode}; see {log_path}")
        if time.time() - t0 > 900:
            proc.kill()
            raise SystemExit("server did not come up in 15 min")
        time.sleep(2)
    load_s = time.time() - t0
    # wait for the n-gram table warm (page cache) so the first tests do not fault it in from USB
    t1 = time.time()
    while time.time() - t1 < 600:
        if "ngram table warm: done" in open(log_path, errors="replace").read()[-200000:]:
            break
        time.sleep(2)
    return proc, load_s, time.time() - t1


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


# ------------------------------------------------------------------ corpus
_CORPUS = None


def corpus():
    global _CORPUS
    if _CORPUS is None:
        parts = []
        for d in CORPUS_DIRS:
            for f in sorted(glob.glob(d + "/*.zig")):
                parts.append(open(f, errors="replace").read())
        _CORPUS = "\n".join(parts)
    return _CORPUS


def chunk(n_tokens, seed):
    """~n_tokens of real source code from a seed-dependent offset (distinct prompts, no cache hits)."""
    c = corpus()
    n_chars = int(n_tokens * 3.2)
    rnd = random.Random(seed)
    off = rnd.randrange(0, max(1, len(c) - n_chars))
    return c[off:off + n_chars]


# ------------------------------------------------------------------ tests
def chat(messages, max_tokens, **kw):
    body = {"model": "test", "messages": messages, "max_tokens": max_tokens, "stream": False}
    body.update(SAMPLING)
    body.update(kw)
    return post("/v1/chat/completions", body)


def timed_request(prompt_tokens, gen_tokens, seed):
    before = len(usage_rows())
    text = chunk(prompt_tokens, seed)
    chat([{"role": "user", "content": "Here is some source code:\n\n" + text +
           "\n\nExplain in detail what this code does, section by section."}], gen_tokens)
    rows = usage_rows()[before:]
    return rows[-1] if rows else None


def rates(r):
    new = r["prompt"] - r.get("cached", 0)
    return {"prompt": r["prompt"], "cached": r.get("cached", 0), "gen": r["gen"],
            "prefill_tps": round(new / (r["prefill_ms"] / 1000), 1) if r.get("prefill_ms") else None,
            "decode_tps": round(r["gen"] / (r["decode_ms"] / 1000), 1) if r.get("decode_ms") else None,
            "ttft_s": round((r.get("prefill_ms", 0)) / 1000, 2)}


def spec_stats(log_path, since_bytes):
    with open(log_path, errors="replace") as f:
        f.seek(since_bytes)
        txt = f.read()
    lines = re.findall(r"\[spec-stats\][^\n]*", txt)
    drafted = accepted = rounds = 0
    for l in lines:
        m = {k: v for k, v in re.findall(r"(\w+)=([\d.]+)", l)}
        if "drafted" in m and "per_draft_pct" in m:
            d = float(m["drafted"])
            drafted += d
            accepted += d * float(m["per_draft_pct"]) / 100
            rounds += float(m.get("attempts", 0))
    return {"n": len(lines), "drafted": int(drafted),
            "acceptance_pct": round(100 * accepted / drafted, 1) if drafted else None,
            "accepted_per_round": round(accepted / rounds, 2) if rounds else None, "sample": lines[-1:]}


def test_perf(log_path):
    res = {"solo": [], "concurrent": {}}
    seed = 1000
    timed_request(512, 32, seed)  # warm-up (kernels, first allocations)
    pos = os.path.getsize(log_path)
    for n in (1024, 8192, 32768, 131072):
        for rep in range(2):
            seed += 1
            r = timed_request(n, 400, seed)
            if r:
                x = rates(r)
                x["target"] = n
                res["solo"].append(x)
                print(f"  solo {n:>6}: prefill {x['prefill_tps']} tok/s, decode {x['decode_tps']} tok/s, gen {x['gen']}", flush=True)
    res["mtp"] = spec_stats(log_path, pos)
    for k in (2, 3):
        before = len(usage_rows())
        with ThreadPoolExecutor(k) as ex:
            list(ex.map(lambda s: chat([{"role": "user", "content": "Here is some source code:\n\n" + chunk(4096, s) +
                                         "\n\nExplain in detail what this code does."}], 400), range(5000 + 10 * k, 5000 + 10 * k + k)))
        rows = usage_rows()[before:]
        xs = [rates(r) for r in rows]
        res["concurrent"][k] = {"per_stream_decode_tps": [x["decode_tps"] for x in xs],
                                "aggregate_decode_tps": round(sum(x["decode_tps"] or 0 for x in xs), 1)}
        print(f"  {k} at once: per stream {res['concurrent'][k]['per_stream_decode_tps']}", flush=True)
    return res


def quality_texts():
    """16 fixed snippets: 8 code (corpus) + 8 prose (READMEs/docs on disk)."""
    texts = [chunk(700, 777 + i) for i in range(8)]
    prose_files = sorted(glob.glob(os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/docs/*.md")))[:40] + \
        sorted(glob.glob(os.path.expanduser("~/.local/opt/mlx-serve-mimo/src/*.md")))
    prose = "\n\n".join(open(f, errors="replace").read() for f in prose_files)
    rnd = random.Random(4242)
    for i in range(8):
        off = rnd.randrange(0, max(1, len(prose) - 2600))
        texts.append(prose[off:off + 2600])
    return texts


def test_quality():
    """Teacher forcing: for each snippet, ask for ONE token at 32 cut points with top-20 logprobs."""
    out = []
    for ti, t in enumerate(quality_texts()):
        cuts = [int(len(t) * (0.45 + 0.016 * j)) for j in range(32)]
        for c in cuts:
            body = {"model": "test", "prompt": t[:c], "max_tokens": 1, "temperature": 0, "logprobs": 20, "stream": False}
            try:
                r = post("/v1/completions", body, timeout=600)
                lp = r["choices"][0].get("logprobs") or {}
                top = (lp.get("top_logprobs") or [{}])[0] if isinstance(lp, dict) else {}
                if not top and isinstance(lp, dict) and lp.get("content"):
                    top = {e["token"]: e["logprob"] for e in lp["content"][0].get("top_logprobs", [])}
                out.append({"text": ti, "cut": c, "token": r["choices"][0]["text"], "top": top})
            except Exception as e:  # noqa: BLE001
                out.append({"text": ti, "cut": c, "error": str(e)})
    print(f"  quality: {len(out)} positions, {sum('error' in o for o in out)} errors", flush=True)
    return out


def test_quality2():
    """Word-boundary teacher forcing: the prompt ends right before a space, so the next token is a
    natural ' word' token. Records the top-20 and the TRUE next token from the real text (the
    longest top-20 entry the continuation starts with), so packs can be scored against the text
    itself (accuracy, log-prob of the true token) and against a reference pack (KL)."""
    out = []
    for ti, t in enumerate(quality_texts()):
        spaces = [i for i in range(int(len(t) * 0.4), int(len(t) * 0.95)) if t[i] == " " and t[i - 1] not in " \n"]
        if len(spaces) < 32:
            continue
        cuts = [spaces[int(j * (len(spaces) - 1) / 31)] for j in range(32)]
        for c in cuts:
            body = {"model": "test", "prompt": t[:c], "max_tokens": 1, "temperature": 0, "logprobs": 20, "stream": False}
            try:
                r = post("/v1/completions", body, timeout=600)
                lp = r["choices"][0].get("logprobs") or {}
                top = (lp.get("top_logprobs") or [{}])[0] if isinstance(lp, dict) else {}
                cont = t[c:c + 40]
                true = max((k for k in top if k and cont.startswith(k)), key=len, default=None)
                out.append({"text": ti, "cut": c, "token": r["choices"][0]["text"], "top": top, "true": true})
            except Exception as e:  # noqa: BLE001
                out.append({"text": ti, "cut": c, "error": str(e)})
    print(f"  quality2: {len(out)} positions, {sum('error' in o for o in out)} errors, "
          f"true token in top-20: {sum(1 for o in out if o.get('true'))}", flush=True)
    return out


def messages_api(body):
    body = {"model": "test", "max_tokens": 2048, **body}
    return post("/v1/messages", body)


def test_tools():
    tools = [{"name": "get_weather", "description": "Current weather for a city.",
              "input_schema": {"type": "object", "properties": {"city": {"type": "string"},
                                                                 "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                               "required": ["city"]}}]
    msgs = [{"role": "user", "content": "What's the weather in Berlin right now, in celsius? Use the tool."}]
    r1 = messages_api({"tools": tools, "messages": msgs})
    uses = [b for b in r1.get("content", []) if b.get("type") == "tool_use"]
    ok1 = bool(uses) and uses[0]["name"] == "get_weather" and "berlin" in json.dumps(uses[0].get("input", {})).lower()
    res = {"tool_call_ok": ok1, "stop_reason": r1.get("stop_reason"), "tool_use": uses[:1]}
    if uses:
        msgs2 = msgs + [{"role": "assistant", "content": r1["content"]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": uses[0]["id"],
                                                      "content": "Berlin: 3 °C, light rain, wind 18 km/h"}]}]
        r2 = messages_api({"tools": tools, "messages": msgs2})
        txt = " ".join(b.get("text", "") for b in r2.get("content", []) if b.get("type") == "text")
        res["followup_ok"] = ("3" in txt and "rain" in txt.lower())
        res["followup_text"] = txt[:300]
    print(f"  tools: {res.get('tool_call_ok')} / follow-up {res.get('followup_ok')}", flush=True)
    return res


def test_image():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (768, 512), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((60, 60, 260, 260), fill=(220, 30, 30))
    d.rectangle((320, 70, 500, 250), fill=(30, 70, 220))
    d.polygon([(560, 260), (700, 260), (630, 70)], fill=(30, 170, 60))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 64)
    except Exception:
        font = ImageFont.load_default()
    d.text((120, 340), "ZEBRA 4729", fill=(0, 0, 0), font=font)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    img.save(os.path.join(HERE, "results", "test_image.png"))
    r = messages_api({"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
        {"type": "text", "text": "List every shape in this image with its color and position (left/middle/right), "
                                 "then transcribe the text exactly."}]}]})
    txt = " ".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    low = txt.lower()
    checks = {"text_4729": "4729" in txt, "text_zebra": "zebra" in low, "red_circle": "red" in low and "circle" in low,
              "blue_square": "blue" in low and ("square" in low or "rectangle" in low),
              "green_triangle": "green" in low and "triangle" in low}
    print(f"  image: {checks}", flush=True)
    return {"checks": checks, "answer": txt[:800]}


def test_needle(n_tokens):
    secret = "The access code for the blue vault is 7-3-9-1-PELICAN."
    body = chunk(n_tokens, 99 + n_tokens)
    pos = int(len(body) * 0.37)
    body = body[:pos] + "\n// NOTE: " + secret + "\n" + body[pos:]
    before = len(usage_rows())
    t = time.time()
    r = chat([{"role": "user", "content": body + "\n\nSomewhere above there is a note with an access code for the blue vault. "
               "What is the access code? Answer with the code only."}], 2048)
    ans = r["choices"][0]["message"].get("content") or ""
    rows = usage_rows()[before:]
    x = rates(rows[-1]) if rows else {}
    ok = "7-3-9-1" in ans and "PELICAN" in ans.upper()
    print(f"  needle {n_tokens}: {'PASS' if ok else 'FAIL'} ({x.get('prompt')} tokens, prefill {x.get('prefill_tps')} tok/s, {time.time()-t:.0f}s)", flush=True)
    return {"target": n_tokens, "ok": ok, "answer": ans[-200:], **x, "wall_s": round(time.time() - t, 1)}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("label")
    ap.add_argument("--only", default="perf,quality,tools,image,needle")
    ap.add_argument("--needle", default="131072")
    ap.add_argument("--skip-start", action="store_true", help="use an already running side instance")
    args = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    log_path = os.path.join(HERE, "logs", args.label + ".log")
    out_path = os.path.join(HERE, "results", args.label + ".json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    res.update({"pack": args.pack, "label": args.label, "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    proc, guard = None, None
    try:
        if not args.skip_start:
            proc, load_s, warm_s = start(args.pack, log_path)
            res["load_s"], res["ngram_warm_wait_s"] = round(load_s, 1), round(warm_s, 1)
            print(f"up in {load_s:.0f}s, n-gram warm {warm_s:.0f}s", flush=True)
            guard = Guard(proc)
            guard.start()
        only = set(args.only.split(","))
        for name, fn in (("tools", test_tools), ("image", test_image), ("perf", lambda: test_perf(log_path)),
                         ("quality", test_quality), ("quality2", test_quality2)):
            if name in only:
                print(f"[{args.label}] {name}", flush=True)
                try:
                    res[name] = fn()
                except Exception as e:  # noqa: BLE001
                    res[name] = {"error": repr(e)}
                    print(f"  {name} failed: {e!r}", flush=True)
                json.dump(res, open(out_path, "w"), indent=1)
                if guard and guard.tripped:
                    break
        if "needle" in only and not (guard and guard.tripped):
            res["needle"] = []
            for n in [int(x) for x in args.needle.split(",") if x]:
                try:
                    res["needle"].append(test_needle(n))
                except Exception as e:  # noqa: BLE001
                    res["needle"].append({"target": n, "error": repr(e)})
                json.dump(res, open(out_path, "w"), indent=1)
                if guard and guard.tripped:
                    break
    finally:
        if guard:
            guard.stop_flag = True
            res["memory"] = guard.peak
            res["guard_tripped"] = guard.tripped
        if proc:
            stop(proc)
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(res, open(out_path, "w"), indent=1)
        print(f"results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
