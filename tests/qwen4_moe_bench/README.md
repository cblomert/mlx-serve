# Qwen4-35B-A3B pack benchmarks

Tools used on 2026-12-04 to pick the production pack of Qwen/Qwen4-35B-A3B (built with
`tests/convert_qwen4_moe.py`) on an M3 Ultra / 256 GB next to a live server.

| file | what it does |
|---|---|
| `serve-test.sh <pack>` | side instance on 127.0.0.1:11236 with production's flags (MTP solo depth 2, interleave 50:64, 6 active), its own HOME (`~/.local/share/qwen35-test`) so logs/usage never mix with production, SSD prefix cache off |
| `bench.py <pack> <label> [--only ...] [--needle N,...] [--skip-start]` | starts the side instance, runs `perf` (prefill/decode at 1k-128k, 2 and 3 concurrent, MTP acceptance from `[spec-stats]`), `quality2` (word-boundary teacher forcing, top-20 logprobs + the true next token from the text), `quality` (old char-cut variant, misleading), `tools`, `image`, `needle`; writes `results/<label>.json`. A memory guard kills the SIDE instance on macOS memory pressure and records how often production was busy (noise indicator) |
| `compare.py <labels...> [--ref2 bf16ref]` | summary: speed, MTP, functional checks, KL / top-1 agreement vs a reference pack, next-token accuracy and log-prob of the true token |
| `image_suite.py [--port N] [--only ...] [--label L]` | real-world vision checks scored against known ground truth: photo, disassembler screenshot, logo, code with a bug, bar chart, 11 px text, two images, image in an earlier turn, dense full-HD terminal and full-page document, 8-frame video; reports media tokens and time to first token. `images/` holds the generated ones (sonoma.jpg / docs_screenshot.png / logo.png are local files, not checked in) |
| `ab_ssd.py <label> <binary> <home> [--resend-only] [--extra-turn]` | SSD tier A/B: one binary on port 11237 with production's cache flags and its own HOME, a 6-turn growing conversation, process disk writes (proc_pid_rusage) + persist log counts; `--resend-only` restarts and replays the last turn from the SSD |
| `restore_check.py <binary> <home>` | SSD restore fidelity: a ~39k-token prefix (planted fact 24k back) + 8 suffixes, top-20 next-token logprobs from the RAM checkpoint vs after a restart that restores the same checkpoint from the SSD |
| `restart-production.sh [max wait min]` | restarts the `com.zerodebug.qwen-serve` LaunchAgent only when no request is running or queued, waits for launchd teardown before bootstrap (the bootstrap race caused a 7.5 min outage), retries, waits for /health |

Paths (binary `~/.local/opt/mlx-serve-yarn`, LaunchAgent label, corpus = this repo's `src/*.zig`)
are this machine's. Timings come from the side instance's usage log; logprobs are deterministic
(an 8-bit pack against itself: 100 % top-1 agreement, KL 0).

Result (KL vs a bf16 reference pack built with `convert_qwen4_moe.py --dense`): 4-bit experts
0.049, gate/up 4 + down 6 0.046, 6-bit 0.028, 8-bit 0.029, 8-bit + 4-bit n-gram + 8-bit embed
0.025; the n-gram table width does not matter; 6-bit decodes slowest (verify kernels fall back to
stock). Chosen: `--bits 8 --ngram-bits 4 --nonexpert-bits 8 --embed-bits 8` (48 GiB), solo decode
127/115/112/105 tok/s at 1k/8k/32k/128k, prefill 1.6-2.0k tok/s, needle PASS at 1,004,465 tokens.

Vision (2026-12-04, production pack): all image checks pass. Without the processor configs in the pack the server caps images at ~1 Mpx and a 1920x1080 terminal misread 0 as 8 in 2 of 4 job IDs; with them (engine cap 2.36 Mpx) 8/8 at ~2.4x the image tokens (photo 964 -> 2307, first token 1.3 -> 3.9 s). Video: motion and color change right, the last frame's label often off by one (frames are merged in pairs).

SSD tier v9 (2026-12-04): spec + QSA history in position chunks. A/B 6 turns 28k->48k: old 2.04 GB written, new 1.54 GB (spec 64-98 MB per turn -> 8-11 MB; this synthetic adds 4k NEW tokens per turn, so trunk chunks dominate). restore_check: old and new binary give identical logprobs after an SSD restore (KL to 5 decimals), but BOTH differ from the RAM/cold path (KL 0.008-0.14, top-1 7/8) while RAM vs cold is exactly 0: a pre-existing SSD restore fidelity gap.
