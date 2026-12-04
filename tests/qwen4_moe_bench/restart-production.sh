#!/usr/bin/env bash
# Restart production qwen-serve safely: wait until no request is running or queued, bootout,
# wait until launchd has really torn the job down (bootstrap right after bootout can fail with
# "Input/output error" and leave production DOWN -- the 2026-10-23 outage), bootstrap with
# retries, then wait for /health and print the served model.
# Usage: restart-production.sh [max idle wait minutes, default 30]
set -uo pipefail
LABEL=com.zerodebug.qwen-serve
DOMAIN="gui/$(id -u)"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
URL=http://127.0.0.1:11234
MAXWAIT_MIN="${1:-30}"

metric() { curl -s "$URL/metrics" | awk -v k="$1" '$1==k{print int($2)}'; }
echo "$(date +%T) waiting for an idle moment (max ${MAXWAIT_MIN} min)"
deadline=$(( $(date +%s) + MAXWAIT_MIN * 60 )); idle=0
while :; do
  run=$(metric vllm:num_requests_running); wait_=$(metric vllm:num_requests_waiting)
  if [ "${run:-0}" = 0 ] && [ "${wait_:-0}" = 0 ]; then idle=$((idle+1)); else idle=0; fi
  [ $idle -ge 5 ] && break                      # idle for 5 consecutive checks (10 s)
  [ "$(date +%s)" -ge $deadline ] && { echo "no idle moment within ${MAXWAIT_MIN} min - not restarting"; exit 3; }
  sleep 2
done
echo "$(date +%T) idle - bootout"
launchctl bootout "$DOMAIN/$LABEL" 2>&1
for i in $(seq 1 60); do launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || break; sleep 1; done
for attempt in 1 2 3 4 5 6 7 8 9 10; do
  if launchctl bootstrap "$DOMAIN" "$PLIST" 2>&1; then echo "$(date +%T) bootstrapped (attempt $attempt)"; break; fi
  sleep 3
done
launchctl print "$DOMAIN/$LABEL" >/dev/null 2>&1 || { echo "!!! job NOT loaded - production is DOWN"; exit 4; }
for i in $(seq 1 600); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' $URL/health)" = 200 ] && { echo "$(date +%T) healthy after ${i}s"; break; }
  sleep 1
done
curl -s $URL/v1/models | head -c 300; echo
