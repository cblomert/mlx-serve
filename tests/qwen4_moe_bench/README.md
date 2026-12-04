# Qwen4-35B-A3B pack benchmarks

Tools used on 2026-12-04 to pick the production pack of Qwen/Qwen4-35B-A3B (built with
`tests/convert_qwen4_moe.py`) on an M3 Ultra / 256 GB next to a live server.

| file | what it does |
|---|---|
| `serve-test.sh <pack>` | side instance on 127.0.0.1:11236 with production's flags (MTP solo depth 2, interleave 50:64, 6 active), its own HOME (`~/.local/share/qwen35-test`) so logs/usage never mix with production, SSD prefix cache off |
| `bench.py <pack> <label> [--only ...] [--needle N,...] [--skip-start]` | starts the side instance, runs `perf` (prefill/decode at 1k-128k, 2 and 3 concurrent, MTP acceptance from `[spec-stats]`), `quality2` (word-boundary teacher forcing, top-20 logprobs + the true next token from the text), `quality` (old char-cut variant, misleading), `tools`, `image`, `needle`; writes `results/<label>.json`. A memory guard kills the SIDE instance on macOS memory pressure and records how often production was busy (noise indicator) |
| `compare.py <labels...> [--ref2 bf16ref]` | summary: speed, MTP, functional checks, KL / top-1 agreement vs a reference pack, next-token accuracy and log-prob of the true token |
| `restart-production.sh [max wait min]` | restarts the `com.zerodebug.qwen-serve` LaunchAgent only when no request is running or queued, waits for launchd teardown before bootstrap (the bootstrap race caused a 7.5 min outage), retries, waits for /health |

Paths (binary `~/.local/opt/mlx-serve-yarn`, LaunchAgent label, corpus = this repo's `src/*.zig`)
are this machine's. Timings come from the side instance's usage log; logprobs are deterministic
(an 8-bit pack against itself: 100 % top-1 agreement, KL 0).

Result (KL vs a bf16 reference pack built with `convert_qwen4_moe.py --dense`): 4-bit experts
0.049, gate/up 4 + down 6 0.046, 6-bit 0.028, 8-bit 0.029, 8-bit + 4-bit n-gram + 8-bit embed
0.025; the n-gram table width does not matter; 6-bit decodes slowest (verify kernels fall back to
stock). Chosen: `--bits 8 --ngram-bits 4 --nonexpert-bits 8 --embed-bits 8` (48 GiB), solo decode
127/115/112/105 tok/s at 1k/8k/32k/128k, prefill 1.6-2.0k tok/s, needle PASS at 1,004,465 tokens.
