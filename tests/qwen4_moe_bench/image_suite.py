#!/usr/bin/env python3
"""Real-world image/video checks against a running server (default production, port 11234).
  python3 image_suite.py [--port 11234] [--only name,...]
Each test: cost (input tokens with the image minus a text-only baseline, time of a 1-token request
= vision encode + prefill) and the answer, scored against known ground truth."""
import argparse, base64, io, json, os, re, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "images")
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=11234); ap.add_argument("--only", default="")
ap.add_argument("--label", default="prod"); ap.add_argument("--thinking", action="store_true")
A = ap.parse_args(); BASE = f"http://127.0.0.1:{A.port}"


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"content-type": "application/json", "x-api-key": "local",
                                                                       "anthropic-version": "2023-06-01"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), time.time() - t


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def img_block(name):
    p = os.path.join(IMG, name)
    mt = "image/jpeg" if name.endswith(".jpg") else "image/png"
    return {"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64(p)}}


def ask(content, max_tokens=1500, history=None):
    msgs = (history or []) + [{"role": "user", "content": content}]
    body = {"model": "qwen4-35b", "max_tokens": max_tokens, "messages": msgs}
    if A.thinking:
        body["thinking"] = {"type": "enabled", "budget_tokens": 4096}; body["max_tokens"] = max_tokens + 4096
    r, dt = post("/v1/messages", body)
    txt = " ".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    return txt, r.get("usage", {}), dt


BASELINE = {}


def cost(blocks, q):
    """input tokens attributable to the media + time to first token (1-token request, fresh prompt)."""
    nonce = f"[run {time.time_ns()}] "  # defeats the prefix cache: the nonce comes first
    _, u0, _ = ask([{"type": "text", "text": nonce + q}], 1)
    nonce = f"[run {time.time_ns()}] "
    _, u1, dt = ask([{"type": "text", "text": nonce}] + blocks + [{"type": "text", "text": q}], 1)
    return u1.get("input_tokens", 0) - u0.get("input_tokens", 0), round(dt, 2)


def score(txt, checks):
    low = txt.lower()
    res = {}
    for k, pat in checks.items():
        res[k] = bool(re.search(pat, low, re.S))
    return res


TESTS = {}


def test(fn):
    TESTS[fn.__name__] = fn
    return fn


@test
def photo():
    q = "Describe this image in two or three sentences: what is it, which colors dominate, and where."
    b = [img_block("sonoma.jpg")]
    return b, q, {"abstract_or_wallpaper": r"abstract|wallpaper|background|digital|stylized|graphic", "green_bottom": r"green",
                  "blue_top": r"blue", "red_orange_band": r"red|orange|coral|salmon|pink", "waves_hills": r"wave|hill|curv|flow|dune|landscape"}


@test
def screenshot():
    q = ("This is a screenshot of a disassembler. Answer briefly: 1) the file path in the File Information panel, "
         "2) the CPU, 3) the address of EntryPoint, 4) the two instructions of that procedure, 5) the window title.")
    b = [img_block("docs_screenshot.png")]
    return b, q, {"path": r"/usr/bin/true", "cpu": r"aarch64|arm64", "addr": r"0x0*100000368|0*100000368",
                  "mov": r"mov\s+w0,\s*#?0x0|mov w0", "ret": r"\bret\b", "title": r"true\.hop"}


@test
def logo():
    q = "What does this logo say, and which colors and materials does the lettering use?"
    return [img_block("logo.png")], q, {"name": r"molten\s?vk", "silver": r"silver|chrome|metal|white|grey|gray",
                                        "red_orange": r"red|orange", "black_bg": r"black|dark"}


@test
def code():
    q = "Transcribe this code exactly, then say what goes wrong when it runs and how to fix it."
    return [img_block("code_bug.png")], q, {"transcribed": r"def average\(values\)", "bug_named": r"len\(value\)",
                                            "nameerror": r"nameerror|not defined|undefined", "fix": r"len\(values\)"}


@test
def chart():
    q = "Read the chart: give its title and the value of every bar, as 'Day: value' lines."
    exp = {"mon": 12, "tue": 30, "wed": 21, "thu": 45, "fri": 8}
    chk = {"title": r"tickets closed per day"}
    for d, v in exp.items():
        chk[f"{d}={v}"] = rf"{d}\w*\W{{0,6}}~?\s*{v}\b"
    return [img_block("chart.png")], q, chk


@test
def small_text():
    q = "Transcribe the text in this image exactly."
    return [img_block("small_text.png")], q, {"order": r"55-b", "city": r"rotterdam", "date": r"14 march", "ref": r"nl-7731-q",
                                              "weight": r"412 kg", "name": r"ilse vermeer", "time": r"09:30"}


@test
def two_images():
    q = "Image 1 and image 2 differ in exactly one detail. What is it?"
    b = [{"type": "text", "text": "Image 1:"}, img_block("diff_a.png"), {"type": "text", "text": "Image 2:"}, img_block("diff_b.png")]
    return b, q, {"triangle": r"triangle", "green": r"green", "orange": r"orange|yellow|amber|brown"}


@test
def history():
    """an image in an earlier turn must still be visible to a follow-up (Claude Code keeps tool images in history)."""
    h = [{"role": "user", "content": [img_block("diff_a.png"), {"type": "text", "text": "What color is the square?"}]},
         {"role": "assistant", "content": [{"type": "text", "text": "The square is blue."}]}]
    q = "In that same image, what exact text is written inside the black-outlined box, and what shape is red?"
    txt, u, dt = ask([{"type": "text", "text": q}], history=h)
    return None, q, {"text": r"build 2047 passed", "circle": r"circle"}, (txt, u, dt)


DENSE = json.load(open(os.path.join(IMG, "dense_truth.json")))


@test
def dense_terminal():
    picks = ["worker-07", "worker-23", "worker-38", "worker-51"]
    q = ("This is a full-HD terminal screenshot with small text. For each of " + ", ".join(picks) +
         " give the job ID and the duration in ms, one line each as 'worker-NN: <job id> <ms>'.")
    chk = {}
    for w in picks:
        jid, ms = DENSE["terminal"][w]
        chk[w + "_id"] = re.escape(jid); chk[w + "_ms"] = rf"{w}\W[^\n]*\b{ms}\b"
    return [img_block("dense_terminal.png")], q, chk


@test
def dense_page():
    picks = [9, 27, 44, 58]
    q = ("For clauses " + ", ".join(f"§{i}" for i in picks) +
         " of this document, give the delivery days and the price, one line each as '§N: <days> days, EUR <price>'.")
    chk = {}
    for i in picks:
        amt, days = DENSE["page"][str(i)]
        chk[f"s{i}_days"] = rf"§{i}\D[^\n]*\b{days} days"; chk[f"s{i}_eur"] = rf"§{i}\D[^\n]*{amt:,}".replace(",", "[,.]?")
    return [img_block("dense_page.png")], q, chk


def frames():
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 40)
    out = []
    for i in range(8):
        img = Image.new("RGB", (640, 360), (235, 235, 235)); d = ImageDraw.Draw(img)
        x = 40 + i * 70; col = (40, 80, 220) if i < 4 else (220, 40, 40)
        d.ellipse((x, 150, x + 70, 220), fill=col); d.text((470, 20), f"T+{i + 1}", fill="black", font=f)
        buf = io.BytesIO(); img.save(buf, "PNG"); out.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    return out


@test
def video():
    q = ("This is a short video. Which way does the ball move, does it change color (from what to what, roughly when), "
         "and what does the label in the top-right corner read at the end?")
    fr = frames()
    content = [{"type": "video_url", "video_url": {"frames": fr, "fps": 2}}, {"type": "text", "text": q}]
    body = {"model": "qwen4-35b", "max_tokens": 1500, "messages": [{"role": "user", "content": content}]}
    t = time.time()
    r, dt = post("/v1/chat/completions", body)
    txt = r["choices"][0]["message"].get("content") or ""
    return None, q, {"left_to_right": r"left to (the )?right|rightward|to the right", "blue_to_red": r"blue.{0,80}red",
                     "t8": r"t\s*\+\s*8"}, (txt, r.get("usage", {}), dt)


def main():
    only = [x for x in A.only.split(",") if x]
    results = {}
    for name, fn in TESTS.items():
        if only and name not in only:
            continue
        out = fn()
        blocks, q, checks = out[:3]
        if blocks is not None:
            toks, t_first = cost(blocks, q)
            txt, u, dt = ask(blocks + [{"type": "text", "text": q}])
        else:
            txt, u, dt = out[3]; toks, t_first = None, None
        s = score(txt, checks)
        results[name] = {"checks": s, "pass": sum(s.values()), "of": len(s), "media_tokens": toks, "ttft_s": t_first,
                         "answer_s": round(dt, 1), "answer": txt}
        print(f"{name:11s} {sum(s.values())}/{len(s)}  media tokens {toks}  first token {t_first}s  "
              f"answer {dt:.1f}s  failed: {[k for k, v in s.items() if not v]}", flush=True)
    path = os.path.join(HERE, "results", f"images_{A.label}.json")
    json.dump(results, open(path, "w"), indent=1)
    print("->", path)


main()
