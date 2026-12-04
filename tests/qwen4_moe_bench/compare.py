#!/usr/bin/env python3
"""Summarise results/<label>.json for the packs: speed, MTP, functional checks, and quality vs a
reference pack (default 8bit) from the teacher-forced top-20 logprobs.

  python3 compare.py [--ref 8bit] 4bit 6bit 8bit
"""
import argparse, json, math, os, statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def load(label):
    return json.load(open(os.path.join(HERE, "results", label + ".json")))


def quality_vs(ref, other):
    """top-1 agreement, KL(ref||other) over ref's top-20 (missing tokens get other's floor), |dlogp| of ref's top-1."""
    key = lambda q: (q["text"], q["cut"])
    o = {key(q): q for q in other.get("quality", []) if "top" in q and q["top"]}
    agree = n = 0
    kls, dlp = [], []
    for q in ref.get("quality", []):
        if "top" not in q or not q["top"] or key(q) not in o:
            continue
        a, b = q["top"], o[key(q)]["top"]
        n += 1
        ta, tb = max(a, key=a.get), max(b, key=b.get)
        agree += ta == tb
        floor = min(b.values())
        kl = 0.0
        for t, lp in a.items():
            kl += math.exp(lp) * (lp - b.get(t, floor))
        kls.append(max(kl, 0.0))
        dlp.append(abs(a[ta] - b.get(ta, floor)))
    if not n:
        return None
    return {"positions": n, "top1_agree_pct": round(100 * agree / n, 1), "kl_mean": round(statistics.mean(kls), 4),
            "kl_p95": round(sorted(kls)[int(0.95 * (len(kls) - 1))], 4), "dlogp_top1_mean": round(statistics.mean(dlp), 4)}


def text_scores(r, ref=None):
    """quality2: accuracy / mean log-prob of the TRUE next token (from the text); KL + top-1 agreement vs ref."""
    q = [x for x in r.get("quality2", []) if x.get("top")]
    if not q:
        return None
    acc = sum(1 for x in q if x.get("true") and max(x["top"], key=x["top"].get) == x["true"]) / len(q)
    lps = [x["top"][x["true"]] if x.get("true") else min(x["top"].values()) - 1.0 for x in q]
    out = {"positions": len(q), "true_top1_acc_pct": round(100 * acc, 1), "true_logprob_mean": round(statistics.mean(lps), 4)}
    if ref is not None:
        rq = {(x["text"], x["cut"]): x for x in ref.get("quality2", []) if x.get("top")}
        kls, agree, n = [], 0, 0
        for x in q:
            y = rq.get((x["text"], x["cut"]))
            if not y:
                continue
            a, b = y["top"], x["top"]
            floor = min(b.values())
            kls.append(max(0.0, sum(math.exp(lp) * (lp - b.get(t, floor)) for t, lp in a.items())))
            agree += max(a, key=a.get) == max(b, key=b.get)
            n += 1
        if n:
            out.update({"kl_vs_ref": round(statistics.mean(kls), 4), "kl_vs_ref_p95": round(sorted(kls)[int(0.95 * (n - 1))], 4),
                        "top1_agree_vs_ref_pct": round(100 * agree / n, 1)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--ref", default="8bit")
    ap.add_argument("--ref2", default="bf16ref", help="reference for quality2 KL")
    args = ap.parse_args()
    res = {l: load(l) for l in args.labels if os.path.exists(os.path.join(HERE, "results", l + ".json"))}
    ref = res.get(args.ref)
    rows = {}
    for l, r in res.items():
        p = r.get("perf", {})
        solo = {}
        for x in p.get("solo", []):
            solo.setdefault(x["target"], []).append(x)
        row = {"pack_gb": None}
        for t, xs in sorted(solo.items()):
            row[f"prefill_{t//1024}k"] = round(statistics.median([x["prefill_tps"] for x in xs if x["prefill_tps"]]), 0)
            row[f"decode_{t//1024}k"] = round(statistics.median([x["decode_tps"] for x in xs if x["decode_tps"]]), 1)
        for k, c in (p.get("concurrent") or {}).items():
            row[f"decode_x{k}_per_stream"] = round(statistics.median([v for v in c["per_stream_decode_tps"] if v]), 1) if c["per_stream_decode_tps"] else None
            row[f"decode_x{k}_total"] = c["aggregate_decode_tps"]
        mtp = p.get("mtp") or {}
        row["mtp_accept_pct"], row["mtp_per_round"] = mtp.get("acceptance_pct"), mtp.get("accepted_per_round")
        row["tools_ok"] = (r.get("tools") or {}).get("tool_call_ok"), (r.get("tools") or {}).get("followup_ok")
        row["image_ok"] = sum((r.get("image") or {}).get("checks", {}).values())
        row["needle"] = [(n["target"], n.get("ok")) for n in r.get("needle", [])]
        row["mem_peak_test_gb"] = round((r.get("memory") or {}).get("test_gb", 0), 1)
        row["guard_tripped"] = r.get("guard_tripped")
        if ref is not None and l != args.ref:
            row["quality_vs_" + args.ref] = quality_vs(ref, r)
        row["quality2"] = text_scores(r, res.get(args.ref2) if args.ref2 in res and l != args.ref2 else None)
        rows[l] = row
    print(json.dumps(rows, indent=1))
    json.dump(rows, open(os.path.join(HERE, "results", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
