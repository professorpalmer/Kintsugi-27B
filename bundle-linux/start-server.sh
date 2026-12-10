#!/usr/bin/env bash
# Kintsugi-27B on one 12 GB NVIDIA card (RTX 20 / 30 / 40 / 50, H100), Linux x86_64: 262,144-token window, tiered K/V cache,
# MTP + lookup drafting. The same defaults and checks as start-server.ps1 of the Windows bundle.
#
#   ./start-server.sh [--port 8080] [--tool-rules on|off] [--wait] [--dry-run]
#
#   --wait     wait until the server answers, send one warm-up request, print the VRAM in use, then return
#   --dry-run  print the settings and the server command line, start nothing
#   --tool-rules on|off  the same as KINTSUGI_TOOL_RULES (the flag wins)
#
# The model file goes in models/Kintsugi-27B-12G.gguf (see README.md). It listens on 127.0.0.1 only (this computer),
# unless you set KINTSUGI_HOST. Stop it with: ./stop.sh
#
# Settings (environment variables; each one also works with the prefix ESCHA_ in place of KINTSUGI_):
#   KINTSUGI_MODEL         model file (default models/Kintsugi-27B-12G.gguf)
#   KINTSUGI_CTX           window in tokens (default 262144; with the tiered cache it is rounded up to a multiple of 32,768)
#   KINTSUGI_KV            K/V cache type: q4_0 (default) | q8_0 | q3_0
#   KINTSUGI_MARGIN        MiB kept free under the card's limit (default 250 with no display on the card, 600 with one)
#   KINTSUGI_CELLS         K/V cells in VRAM (skips the arithmetic below)
#   KINTSUGI_DRAFT         auto (default: DFlash2 draft 7 when the drafter file is there, else MTP 3 + lookup) | dflash |
#                          mtp | off; a number = the MTP draft size (0 = no drafting)
#   KINTSUGI_DRAFTER       DFlash2 drafter file (default models/dflash-Qwen3.8-27B-Q4_0.gguf; an optional download)
#   KINTSUGI_VISION        auto (default: images on when the projector file is there; the projector on the CPU on a card
#                          under 16 GB, on the GPU from 16 GB) | gpu | cpu | off. cpu: no VRAM cost, an image reads in
#                          5-25 s; gpu: ~1.3 GB of VRAM (fewer K/V cells in VRAM), an image reads in 1-3 s
#   KINTSUGI_MMPROJ        vision projector file (default models/mmproj-Qwen3.8-27B-Q8_0.gguf; an optional download)
#   KINTSUGI_IMAGE_MAX_TOKENS  tokens for one image at most (default 2048; a larger image is scaled down to fit)
#   KINTSUGI_THINK         medium (default) | off
#   KINTSUGI_EFFORT        the default reasoning effort: medium (default) | xhigh | low. A request can set its own
#                          ("reasoning_effort"); a word that is not xhigh, medium or low gets this default. xhigh thinks
#                          longer and is slower (see README.md)
#   KINTSUGI_READ          fast (default: int8 read of long prompts) | exact
#   KINTSUGI_HEAD2         two-stage output head: exact candidates for each row (default 512; 0 = off)
#   KINTSUGI_HOST          address clients connect to (default 127.0.0.1 = this computer only; 0.0.0.0 = your network:
#                          then set KINTSUGI_KEY_FILE too, or anyone on the network can use your GPU)
#   KINTSUGI_KEY_FILE      API key file; with it, clients must send "Authorization: Bearer <key>"
#   KINTSUGI_LAYER         1 (default) = saved conversations through the layer (needs Python 3.10+); 0 = plain server
#   KINTSUGI_TOOL_RULES    off (default) | on: the layer adds three short rules (layer/tool-rules.txt) to the system
#                          message of each request that carries tools (agents): call only the listed tools, ask the
#                          user to do a step that no listed tool can do, hand over only when the allowed steps are
#                          used up. Requests without tools do not change. Needs the layer (KINTSUGI_LAYER=1)
#   KINTSUGI_SLOT_SAVE_PATH  folder of the saved conversations (default slots/ in this folder)
#   KINTSUGI_SLOT_CACHE_GB   size limit of that folder in GB (default 20; the oldest files are removed past it)
#   KINTSUGI_CPU           auto (default: the CPU library that this CPU can run) | avx2 | avx (the AVX + F16C library,
#                          for CPUs without AVX2, for example Intel Ivy Bridge)
#   KINTSUGI_UB            micro-batch for prompt reads (default 1024; 512 saves about 146 MiB and reads 8-13 % slower)
#   KINTSUGI_ALIAS         the model name that /v1/models lists and replies carry (default kintsugi; an --alias in
#                          KINTSUGI_EXTRA wins)
#   KINTSUGI_EXTRA         more llama-server arguments
#   KINTSUGI_CHAT_TEMPLATE chat template file (default templates/kintsugi.jinja); "model" = the template inside the
#                          model file; any other value = the path of your own template
#   GGML_CUDA_KV_TIER_STAGING_AHEAD  K/V look-ahead in MiB: the engine copies the K/V cells in system RAM ahead of
#                          use. Default 16 with the DFlash2 drafter (faster replies in long chats; about 32 MiB of
#                          VRAM); not set with MTP + lookup drafting. Your value wins (0 = off)
#   LLAMA_SPEC_VERIFY_MAX_ROWS  tokens in one draft check batch at most. Default 3 on a Turing card (compute capability
#                          7.5: RTX 20, GTX 16, TITAN RTX, Quadro RTX, T4) with drafting on, so that the output with
#                          drafting is equal to the output without drafting (issue #44); not set on other cards. Your
#                          value wins (33 = the v1.2.5 limit; 0 = no limit)
#   KINTSUGI_RESTART       0 or not set (default) = off. 1 to 5 = when the server stops after "ready" (a crash: any exit
#                          status but 0, 130 and 143), start it again, at most this many times in total for one launcher
#                          start. A supervisor process (this script, in its own session) starts the server and reads its
#                          exit code. Log: logs/restart.log.
#                          stop.sh stops the supervisor too. With or without --wait: restarts start when the server
#                          is ready (with --wait: at the "ready" line; without: when the server answers on 127.0.0.1
#                          after this script has ended). A stop before that is not restarted
#   KINTSUGI_TEST_DRIVER   replaces the driver version that nvidia-smi gives (tests)
set -u
# the bundle folder, resolved (readlink -f): the same path whether the script, the folder or a parent is reached
# through a symlink, so start-server.sh and stop.sh always agree on the layer and engine paths
ROOT="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
pick() {   # pick NAME DEFAULT: KINTSUGI_NAME, else ESCHA_NAME, else DEFAULT
  local a="KINTSUGI_$1" b="ESCHA_$1"
  if [ -n "${!a:-}" ]; then echo "${!a}"; elif [ -n "${!b:-}" ]; then echo "${!b}"; else echo "$2"; fi
}
PORT=8080; WAIT=0; DRY=0; RULES_FLAG=""; SUPERVISE=""
ORIG_ARGS=("$@")   # for the one DFlash2 -> MTP retry (retry_mtp below)
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --wait) WAIT=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --tool-rules) RULES_FLAG="${2:-}"; shift 2 ;;
    --supervise) SUPERVISE="${2:-}"; shift 2 ;;   # restart option: the supervisor (started by this script)
    *) echo "unknown argument: $1 (use --port N, --tool-rules on|off, --wait, --dry-run)"; exit 2 ;;
  esac
done

# ---- Restart option (issue #42). KINTSUGI_RESTART=N, N = 1 to 5: the launcher does not start the server itself. It
# ---- writes logs/restart-state.json (server program, arguments, environment, ports, log, N) and starts ONE supervisor:
# ---- `setsid bash start-server.sh --supervise <state file>`, input from /dev/null, output to logs/supervisor.log (so a
# ---- caller that captures the launcher output gets its end after "ready"). The supervisor starts the server as its
# ---- child, writes logs/server.pid, and writes logs/server-exit.txt (pid, exit code, time) when the server ends. After
# ---- "ready" it starts a stopped server again, at most N times in total; each step is in logs/restart.log. "ready":
# ---- with --wait the launcher writes logs/supervisor.ready at its "ready" line; without --wait (or when the launcher
# ---- ended without it) the supervisor writes it when the launcher has ended and the server answers /health on
# ---- 127.0.0.1. Not set or 0: the launcher starts the server itself, as before, and writes no
# ---- file of the restart option.
iso_time() { date +%Y-%m-%dT%H:%M:%S%:z; }
write_atomic() { printf '%s\n' "$2" > "$1.$$.tmp" && mv -f "$1.$$.tmp" "$1"; }
format_rc() {   # format_rc STATUS: an exit status, with the signal named for 129 to 192 when bash knows the signal
  local s=""
  if [ "$1" -gt 128 ] && [ "$1" -le 192 ] && s="$(kill -l $(($1 - 128)) 2> /dev/null)" && [ -n "$s" ]; then echo "$1 (signal $(($1 - 128)), SIG${s#SIG})"; else echo "$1"; fi
}
proc_start() {   # proc_start PID: the start time of a process (field 22 of /proc/PID/stat), empty when it is gone or a zombie
  local s; s="$(cat "/proc/$1/stat" 2> /dev/null)" || return 0
  s="${s##*) }"; set -- $s; [ "${1:-}" = Z ] && return 0; echo "${20:-}"
}
# The driver frees the memory of a stopped process a moment later: wait (up to 20 s) until nvidia-smi memory.used is at
# most BASE + 64 MiB. gpu_free_wait BASE sets GPU_WAITED (seconds) and GPU_USED (MiB).
gpu_free_wait() {
  local i u=""; GPU_WAITED=0
  for i in $(seq 1 20); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
    [ -n "$u" ] && [ "$u" -le $(($1 + 64)) ] && break; sleep 1; GPU_WAITED=$((GPU_WAITED + 1))
  done
  GPU_USED="$u"
}
# A driver the runtime cannot use (or no CUDA device) does not stop the engine: it runs on the CPU, very slowly, and still
# answers. no_gpu_message LOG prints the stop message when the server log shows that.
no_gpu_message() {
  [ -f "$1" ] && grep -q -F -e 'failed to initialize CUDA' -e 'no usable GPU found' "$1" \
    && echo "the engine could not use the GPU (see $1): update the NVIDIA driver to $MIN_DRIVER or newer"
}
json_str() { local s="$1"; s="${s//\\/\\\\}"; s="${s//\"/\\\"}"; s="${s//$'\t'/\\t}"; s="${s//$'\r'/\\r}"; s="${s//$'\n'/\\n}"; printf '"%s"' "$s"; }
json_unstr() { local s="$1"; s="${s#\"}"; s="${s%\"}"; s="${s//\\\\/$'\001'}"; s="${s//\\\"/\"}"; s="${s//\\t/$'\t'}"; s="${s//\\r/$'\r'}"; s="${s//\\n/$'\n'}"; s="${s//$'\001'/\\}"; printf '%s' "$s"; }
state_get() {   # state_get FILE KEY: one value of the state file (written by write_state below: one key per line)
  local l; l="$(grep -m1 "^  \"$2\": " "$1" 2> /dev/null)" || return 1
  l="${l#*\": }"; l="${l%,}"; json_unstr "$l"
}
supervise() {   # supervise STATE_FILE: runs in the supervisor process
  local STATE="$1" LOGS RLOG ID PROG SLOG N SPORT LPID LSTART RETRY BINDIR READY_S=300 k=0 SPID RC CODE why l d up stamp kept i
  local CPORT USED0 PID_DELAY=0 MIN_DRIVER="" GPU_WAITED GPU_USED src dst how
  LOGS="$(dirname "$STATE")"; RLOG="$LOGS/restart.log"
  rlog() { echo "$(iso_time) $*" >> "$RLOG"; }
  ID="$(state_get "$STATE" id)"; PROG="$(state_get "$STATE" program)"; SLOG="$(state_get "$STATE" log)"
  N="$(state_get "$STATE" restarts)"; SPORT="$(state_get "$STATE" server_port)"; LPID="$(state_get "$STATE" launcher_pid)"
  LSTART="$(state_get "$STATE" launcher_start)"; CPORT="$(state_get "$STATE" port)"; USED0="$(state_get "$STATE" used_mib)"
  RETRY="$(state_get "$STATE" retry)"; BINDIR="$(dirname "$PROG")"
  [[ "${KINTSUGI_TEST_RESTART_READY_S:-}" =~ ^[0-9]+$ ]] && READY_S=$KINTSUGI_TEST_RESTART_READY_S
  # test hook: wait this many seconds between the first server start and the server.pid write
  [[ "${KINTSUGI_TEST_RESTART_PID_DELAY_S:-}" =~ ^[0-9]+$ ]] && PID_DELAY=$KINTSUGI_TEST_RESTART_PID_DELAY_S
  local SARGS=()
  while IFS= read -r l; do SARGS+=("$(json_unstr "${l%,}")"); done < <(sed -n '/^  "args": \[$/,/^  \],$/p' "$STATE" | sed '1d;$d' | sed 's/^    //')
  echo "$(iso_time) supervisor pid $$, state file $STATE"
  ours() { [ -f "$STATE" ] && [ "$(state_get "$STATE" id)" = "$ID" ]; }
  start_srv() {
    "$PROG" "${SARGS[@]}" > "$SLOG.out" 2> "$SLOG" < /dev/null & SPID=$!
    [ "$PID_DELAY" -gt 0 ] && { sleep "$PID_DELAY"; PID_DELAY=0; }
    write_atomic "$LOGS/server.pid" "$SPID"
    # after a restart the launcher's logs/server-<port>.pid names the new server (the launcher wrote the first one)
    [ "$k" -gt 0 ] && [ -n "$CPORT" ] && echo "$SPID" > "$LOGS/server-$CPORT.pid"
  }
  exit_file() { wait "$SPID"; RC=$?; CODE="$(format_rc "$RC")"; write_atomic "$LOGS/server-exit.txt" "$SPID $CODE $(iso_time)"; }
  # Restarts are armed ("ready") when (a) the launcher wrote supervisor.ready (only with --wait: after its warm-up, VRAM
  # line and DFlash2 -> MTP retry), or (b) the launcher process has ended and the server answers
  # http://127.0.0.1:<server port>/health with 200 (GET only, no warm-up; the supervisor listens on nothing). No arming
  # while the launcher runs: the launcher can still stop the server itself (retry, failed warm-up). The retry start
  # replaces the launcher by exec, so it keeps the launcher pid and start time.
  local ARMED=0 NEXT=0
  # the launcher is alive: its pid runs with the start time that the launcher wrote (any script name: a symlink works)
  launcher_alive() { kill -0 "$LPID" 2> /dev/null && [ "$(proc_start "$LPID")" = "$LSTART" ]; }
  armed() {
    [ -f "$LOGS/supervisor.ready" ] && { rlog "restarts on: the launcher reported ready (--wait)"; return 0; }
    launcher_alive && return 1
    [ "$(date +%s)" -lt "$NEXT" ] && return 1
    NEXT=$(( $(date +%s) + 1 ))
    curl -sf --noproxy '*' -m 2 "http://127.0.0.1:$SPORT/health" > /dev/null 2>&1 || return 1
    [ -f "$LOGS/supervisor.ready" ] && { rlog "restarts on: the launcher reported ready (--wait)"; return 0; }
    write_atomic "$LOGS/supervisor.ready" "$(iso_time) supervisor"
    rlog "restarts on: the server answers on 127.0.0.1:$SPORT/health (the launcher has ended)"
  }
  start_srv
  if [ "$RETRY" = true ]; then rlog "supervisor started for the DFlash2 -> MTP retry (server pid $SPID)"
  else rlog "supervisor started: at most $N restarts after a server stop (server pid $SPID)"; fi
  while true; do
    why=exit
    while kill -0 "$SPID" 2> /dev/null; do
      [ -f "$LOGS/restart.stop" ] && { why=stop; break; }
      ours || { why=gone; break; }
      [ $ARMED = 0 ] && armed && ARMED=1
      sleep 0.5
    done
    [ $why = stop ] && { rlog "no restart: stopped by stop.sh"; return 0; }
    [ $why = gone ] && { rlog "no restart: the state file was replaced by a new launcher start"; return 0; }
    exit_file
    [ $ARMED = 0 ] && [ -f "$LOGS/supervisor.ready" ] && { ARMED=1; rlog "restarts on: the launcher reported ready (--wait)"; }
    if [ $ARMED = 0 ]; then
      # stopped before "ready": the launcher prints the failure (it reads server-exit.txt). It deletes that file only
      # for its one DFlash2 -> MTP retry; no restart here in either case.
      for i in $(seq 1 2400); do { [ -f "$LOGS/server-exit.txt" ] && kill -0 "$LPID" 2> /dev/null; } || break; sleep 0.25; done
      if [ ! -f "$LOGS/server-exit.txt" ]; then
        rlog "start failed (exit $CODE) before ready: the launcher retries once with MTP + lookup (DFlash2 -> MTP retry)"
      else rlog "start failed (exit $CODE)"; fi
      return 0
    fi
    rlog "server exit code $CODE (read by the parent process)"
    [ -f "$LOGS/restart.stop" ] && { rlog "no restart: stopped by stop.sh"; return 0; }
    # only a crash is restarted: 0 (normal end), 130 (SIGINT) and 143 (SIGTERM: kill, pkill) are a clean stop. 137
    # (SIGKILL, also the out-of-memory killer) and all other codes are restarted
    case "$RC" in 0|130|143) rlog "exit code ${CODE}: a clean stop, no restart"; return 0 ;; esac
    [ "$k" -ge "$N" ] && { rlog "restart limit reached ($N)"; return 0; }
    ours || { rlog "no restart: the state file was replaced by a new launcher start"; return 0; }
    for d in /proc/[0-9]*; do
      [ "$(readlink "$d/exe" 2> /dev/null)" = "$BINDIR/llama-server" ] && { rlog "no restart: a server of this folder still runs (pid ${d#/proc/})"; return 0; }
    done
    if (exec 3<> "/dev/tcp/127.0.0.1/$SPORT") 2> /dev/null \
       || { command -v ss > /dev/null && [ -n "$(ss -H -ltn "sport = :$SPORT" 2> /dev/null)" ]; }; then
      rlog "no restart: port $SPORT in use"; return 0
    fi
    k=$((k + 1))
    stamp="$(date +%Y%m%d-%H%M%S)"; kept="$LOGS/server-stop-$k-$stamp.log"
    # keep the stopped server's logs: rename them; when the rename fails, copy them
    for src in "$SLOG" "$SLOG.out"; do
      [ -f "$src" ] || continue
      dst="$kept${src#"$SLOG"}"; how=""
      if mv -f "$src" "$dst" 2> /dev/null; then how=renamed; elif cp -f "$src" "$dst" 2> /dev/null; then how=copied; fi
      case "$how" in
        renamed) rlog "log kept: $(basename "$src") renamed to $(basename "$dst")" ;;
        copied) rlog "log kept: $(basename "$src") copied to $(basename "$dst") (the rename failed)" ;;
        *) rlog "log not kept: $(basename "$src") (rename and copy failed); the restarted server writes a new $(basename "$src")" ;;
      esac
    done
    # the driver frees the stopped server's GPU memory a moment later (the same wait as the DFlash2 -> MTP retry)
    if [ -n "$USED0" ]; then
      if command -v nvidia-smi > /dev/null; then
        gpu_free_wait "$USED0"
        if [ "$GPU_WAITED" -ge 20 ]; then rlog "GPU memory: still ${GPU_USED:-?} MiB used after 20 s (before the server start: $USED0 MiB); restart anyway"
        else rlog "GPU memory: freed after $GPU_WAITED s ($GPU_USED MiB used, before the server start: $USED0 MiB)"; fi
      else rlog "GPU memory: no check (no nvidia-smi)"; fi
    fi
    start_srv
    rlog "restart $k of $N: started (pid $SPID)"
    up=0
    for i in $(seq 1 "$READY_S"); do
      kill -0 "$SPID" 2> /dev/null || { exit_file; rlog "restart $k of $N: the start failed (exit $CODE)"; return 0; }
      [ -f "$LOGS/restart.stop" ] && { rlog "restart $k of $N: stopped by stop.sh before ready"; return 0; }
      curl -sf --noproxy '*' -m 3 "http://127.0.0.1:$SPORT/health" > /dev/null 2>&1 && { up=1; break; }
      sleep 1
    done
    if [ $up = 0 ]; then
      kill -9 "$SPID" 2> /dev/null; exit_file
      rlog "restart $k of $N: the start failed (not ready after $READY_S s)"; return 0
    fi
    # a server that runs on the CPU (no usable GPU, for example after a driver fault) answers too: not ready
    if [ -n "$(no_gpu_message "$SLOG")" ]; then
      kill -9 "$SPID" 2> /dev/null; exit_file
      rlog "restart $k of $N: the start failed (no usable GPU, see $SLOG): the server is stopped, no further restart"; return 0
    fi
    rlog "restart $k of $N: ready"
  done
}
if [ -n "$SUPERVISE" ]; then supervise "$SUPERVISE"; exit 0; fi
declare -A ENV0=(); for n in $(compgen -e); do ENV0[$n]="${!n-}"; done   # the environment at the start (restart option)
RESTART_SET="$(pick RESTART '')"; RESTART_N=0
if [ -n "$RESTART_SET" ]; then
  case "$RESTART_SET" in
    [0-5]) RESTART_N=$RESTART_SET ;;
    *) echo "usage: KINTSUGI_RESTART must be 0 (off) or 1 to 5 (restarts in total after a server stop), got '$RESTART_SET'"; exit 2 ;;
  esac
fi
# Every manual start deletes the files of an earlier restart run (only the ones present; no output); the one DFlash2 ->
# MTP retry start deletes only server.pid, server-exit.txt and supervisor.ready. restart.log, supervisor.log and the kept
# server-stop-*.log files stay.
if [ $DRY = 0 ]; then
  if [ -n "${KINTSUGI_DFLASH_RETRIED:-}" ]; then RM_FILES="server.pid server-exit.txt supervisor.ready"
  else RM_FILES="restart-state.json server.pid server-exit.txt supervisor.ready restart.stop"; fi
  for f in $RM_FILES; do [ -e "$ROOT/logs/$f" ] && rm -f "$ROOT/logs/$f"; done
fi

MODEL="$(pick MODEL "$ROOT/models/Kintsugi-27B-12G.gguf")"
BIN="$ROOT/bin"
CTX="$(pick CTX 262144)"
KV="$(pick KV q4_0)"
THINK="$(pick THINK medium)"
# Reasoning effort: the template accepts xhigh, medium and low (it stops with an error on any other word).
EFFORT="$(pick EFFORT medium | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
case "$EFFORT" in medium|xhigh|low) ;; *) echo "KINTSUGI_EFFORT must be medium, xhigh or low (got '$EFFORT')"; exit 1 ;; esac
# Tool rules (layer/tool-rules.txt): the default of this release.
TOOL_RULES_DEFAULT=off
RULES="${RULES_FLAG:-$(pick TOOL_RULES $TOOL_RULES_DEFAULT)}"; RULES="$(echo "$RULES" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
case "$RULES" in on|1) RULES=on ;; off|0) RULES=off ;; *) echo "KINTSUGI_TOOL_RULES (or --tool-rules) must be on or off (got '$RULES')"; exit 1 ;; esac
# The CUDA runtime in bin/ sets the driver floor. This build uses CUDA 12.8, which needs driver 570 or newer.
MIN_DRIVER=570
if [ ! -f "$MODEL" ]; then
  echo "Kintsugi-27B: model file not found: $MODEL"
  echo "  Download Kintsugi-27B-12G.gguf from https://huggingface.co/CaryPalmer/Kintsugi-27B"
  echo "  and put it in $ROOT/models. SHA-256 0510bae82445dc53dbc7d0d842d8b7e146b8eafce0837e39b157d411e48c8a74"
  echo "  (check it with: sha256sum models/Kintsugi-27B-12G.gguf). Or set KINTSUGI_MODEL to the file's path."
  exit 1
fi
[ -x "$BIN/llama-server" ] || { echo "llama-server not found in $BIN"; exit 1; }
command -v nvidia-smi > /dev/null || { echo "nvidia-smi not found: install the NVIDIA driver"; exit 1; }
# Every shared library of the engine must be found (bin/ first). A missing one stops the server at once, and the loader
# error is only in the log.
MISSING="$(LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$BIN/llama-server" 2> /dev/null | awk '/not found/ { print $1 }' | sort -u | tr '\n' ' ')"
if [ -n "$MISSING" ]; then
  echo "Kintsugi-27B: the engine needs shared libraries that this computer does not have: $MISSING"
  exit 1
fi
command -v curl > /dev/null || { echo "curl not found: install curl (the start uses it to check the server)"; exit 1; }

# ---- NVIDIA driver ------------------------------------------------------------------------------------------------------
DRIVER="$(pick TEST_DRIVER '')"
[ -z "$DRIVER" ] && DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | head -1 | tr -d ' ')"
if [[ "$DRIVER" =~ ^([0-9]+)\. ]]; then
  if [ "${BASH_REMATCH[1]}" -lt "$MIN_DRIVER" ]; then
    echo "NVIDIA driver $DRIVER is too old: Kintsugi needs driver $MIN_DRIVER or newer (CUDA 12.8). Update the driver, then start again."
    exit 1
  fi
else
  echo "WARN   could not read the NVIDIA driver version from nvidia-smi: the driver check is skipped"
fi

# ---- Card generation: bin/ has native code for compute capability 7.5 / 8.6 / 8.9 (RTX 20 / 30 / 40), 9.0 (H100 / H200)
# and 12.0 (RTX 50), and portable code (compute_90 PTX) that newer cards compile at the first start. CUDA loads only the
# code of your card, so the code for the other cards costs no VRAM or speed. KINTSUGI_TEST_CC=<x.y> replaces the value
# that nvidia-smi gives (tests).
CC="$(pick TEST_CC '')"
[ -z "$CC" ] && CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i 0 2> /dev/null | head -1 | tr -d ' ')"
SUPPORTED="RTX 20 / 30 / 40 / 50 cards with 12 GB or more, and H100 / H200"
if [[ "$CC" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
  CCMAJ=${BASH_REMATCH[1]}; CCMIN=${BASH_REMATCH[2]}; CCN=$((10 * CCMAJ + CCMIN))
  if [ "$CCN" -lt 75 ]; then
    echo "This NVIDIA card (compute capability $CC) is older than RTX 20 (Turing, 7.5): Kintsugi-27B has no code for it. Supported: $SUPPORTED."
    exit 1
  elif { [ "$CCMAJ" = 7 ] && [ "$CCN" -ne 75 ]; } || { [ "$CCMAJ" = 8 ] && [ "$CCMIN" -lt 6 ]; }; then
    echo "This NVIDIA card (compute capability $CC, for example a V100 / A100 / A30) has no code in this bundle. Supported: $SUPPORTED."
    exit 1
  elif [ "$CCN" -ge 90 ] && [ "$CCN" -ne 90 ] && [ "$CCN" -ne 120 ]; then
    echo "note   this card (compute capability $CC) runs the engine's portable code: the driver compiles it at the first start (several minutes, once, then cached). We have not tested this card."
    # the driver's compile cache must hold all of it, or every start compiles again: 4 GiB (the largest value)
    export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
  fi
else
  echo "WARN   could not read the card's compute capability from nvidia-smi: the card check is skipped"
fi
# Turing (compute capability 7.5, issue #44): the engine computes a batch of 4 or more tokens with other kernels than one
# token, so drafting changes the output. A card that is 7.5 among all the cards that nvidia-smi lists (the server uses
# them all) gets the draft check limit below. A 7.5 line counts also when nvidia-smi exits with an error (another card
# can cause that); no 7.5 line: no limit.
CC_ALL="$(pick TEST_CC '')"
[ -z "$CC_ALL" ] && { CC_ALL="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null)" || true; }
TURING=0; printf '%s\n' "$CC_ALL" | tr -d ' \t\r' | grep -q -x '7\.5' && TURING=1

# ---- CPU (issue #21): bin/libggml-cpu.so.0 is built for AVX2 + FMA + BMI2 + F16C (Intel Haswell 2013 / AMD Zen 2017 or
# ---- newer); bin/cpu-avx/libggml-cpu.so.0 for AVX + F16C (Intel Ivy Bridge 2012 or newer). On a CPU without AVX2, FMA
# ---- or BMI2 the launcher puts bin/cpu-avx first on LD_LIBRARY_PATH (no file in bin/ changes). The GPU does nearly all
# ---- of the work, so the speed is about the same. KINTSUGI_CPU=auto (default) | avx2 | avx; KINTSUGI_TEST_CPU_FLAGS
# ---- replaces the flags line of /proc/cpuinfo (tests).
CPU_NAME="$(grep -m1 '^model name' /proc/cpuinfo 2> /dev/null | cut -d: -f2- | sed 's/^ *//; s/  */ /g')"
CPU_FLAGS=" $(pick TEST_CPU_FLAGS "$(grep -m1 '^flags' /proc/cpuinfo 2> /dev/null | cut -d: -f2-)") "
has_flag() { case "$CPU_FLAGS" in *" $1 "*) return 0 ;; esac; return 1; }
CPU_WANT="$(pick CPU auto | tr '[:upper:]' '[:lower:]')"
case "$CPU_WANT" in
  auto)
    if [ -z "${CPU_FLAGS// /}" ]; then CPU_LIB=avx2   # no flags to read: keep the default library
    elif has_flag avx2 && has_flag fma && has_flag bmi2 && has_flag f16c; then CPU_LIB=avx2
    elif has_flag avx && has_flag f16c; then CPU_LIB=avx
    else
      echo "This CPU (${CPU_NAME:-unknown}) lacks AVX or F16C: the engine needs at least AVX + F16C (Intel Ivy Bridge 2012 / AMD 2012 or newer). Kintsugi-27B can not run on it."
      exit 1
    fi ;;
  avx2|avx) CPU_LIB=$CPU_WANT ;;
  *) echo "KINTSUGI_CPU must be auto, avx2 or avx (got '$CPU_WANT')"; exit 1 ;;
esac
CPU_PATH=""
if [ "$CPU_LIB" = avx ]; then
  [ -f "$BIN/cpu-avx/libggml-cpu.so.0" ] || { echo "the CPU library $BIN/cpu-avx/libggml-cpu.so.0 is missing (unpack the bundle again)"; exit 1; }
  CPU_PATH="$BIN/cpu-avx:"
  echo "cpu    ${CPU_NAME:-this CPU}: $([ "$CPU_WANT" = avx ] && echo KINTSUGI_CPU=avx || echo "no AVX2 / FMA / BMI2"), so the engine uses its AVX + F16C CPU library (bin/cpu-avx/). The GPU does nearly all of the work; the speed is about the same."
fi

SP=""; LP=""; SP_START=""
# ours_pid PID: with the restart option the server is not a child of the launcher (the launcher has its pid only): it is
# stopped only when that pid is still a llama-server of this folder's bin with the same start time. Else always true.
ours_pid() {
  [ "$RESTART_N" -gt 0 ] && [ "$1" = "$SP" ] || return 0
  [ "$(readlink "/proc/$1/exe" 2> /dev/null)" = "$BIN/llama-server" ] && [ "$(proc_start "$1")" = "$SP_START" ]
}
stop_no_gpu() {
  [ -n "$SP" ] && ours_pid "$SP" && kill -9 "$SP" 2> /dev/null
  [ -n "$LP" ] && kill -9 "$LP" 2> /dev/null
  echo "$1"
  exit 1
}

# ---- VRAM line: how many K/V cells fit in VRAM; the rest of the window lives in system RAM -----------------------------
case "$KV" in
  q8_0) HALF=17408 ;; q4_0) HALF=9216 ;; q3_0) HALF=7168 ;;
  *) echo "KINTSUGI_KV must be one of: q8_0, q4_0, q3_0"; exit 1 ;;
esac
CELL=$((2 * HALF))
IFS=',' read -r TOTAL USED DISP < <(nvidia-smi --query-gpu=memory.total,memory.used,display_active --format=csv,noheader,nounits | head -1)
TOTAL=$(echo "$TOTAL" | tr -dc '0-9'); USED=$(echo "$USED" | tr -dc '0-9'); DISP=$(echo "$DISP" | tr -d ' ')
# A display on the card = a graphics process (type G or C+G) in nvidia-smi's process table. display_active is not used:
# a headless server GPU can report "Enabled" (seen on a rented RTX 4070, driver 580). KINTSUGI_MARGIN overrides.
GFX=$(nvidia-smi 2> /dev/null | grep -c -E '^\|[[:space:]]+[0-9]+[[:space:]]+[^[:space:]]+[[:space:]]+[^[:space:]]+[[:space:]]+[0-9]+[[:space:]]+(G|C\+G)[[:space:]]')
HEADLESS=1; [ "${GFX:-0}" -gt 0 ] && HEADLESS=0
[ "$TOTAL" -lt 11500 ] && echo "WARN   this card has $TOTAL MiB of VRAM. Kintsugi-27B needs a 12 GB card (the model alone takes about 9.5 GB): it may not load, or most of the context will be in system RAM and slow."
MARGIN="$(pick MARGIN $([ $HEADLESS = 1 ] && echo 250 || echo 600))"
if [ -n "$(pick MARGIN '')" ]; then MARGIN_WHY="KINTSUGI_MARGIN"; elif [ $HEADLESS = 1 ]; then MARGIN_WHY="no display on this card"; else MARGIN_WHY="display on this card: a graphics process in nvidia-smi; KINTSUGI_MARGIN=250 if that is wrong"; fi
# Fixed footprint at load without the K/V cells (measured on an RTX 4070 with the 10,546,686,688-byte file); a model file
# of another size moves it by the difference.
SIZE=$(stat -L -c %s "$MODEL")   # -L: the size of the model file itself, also when $MODEL is a symlink
HEAD_MIB=$(( (SIZE - 10546686688) / 1048576 ))
# ---- Drafting: DFlash2 (draft 7) when its drafter file is there, else the model's own MTP block (draft 3) + lookup ------
# The DFlash2 drafter is an optional download (models/dflash-Qwen3.8-27B-Q4_0.gguf, see README.md). It takes about 0.8 GB
# of VRAM, so fewer K/V cells fit in VRAM; measured on an RTX 4070 with these settings: about +25 to +35 % decode at
# 4k-64k tokens, about +23 % at 117k, the same speed at 245k.
DRAFTER="$(pick DRAFTER "$ROOT/models/dflash-Qwen3.8-27B-Q4_0.gguf")"
DRAFT_SET="$(pick DRAFT auto | tr '[:upper:]' '[:lower:]')"
DRAFT_NOTE=""; MTP_DRAFT=3
case "$DRAFT_SET" in
  auto)   if [ -f "$DRAFTER" ]; then MODE=dflash; else MODE=mtp
            DRAFT_NOTE="note   DFlash2 drafter not found ($DRAFTER): MTP + lookup drafting. For about 25-35 % faster decode up to ~64k tokens (about 23 % at 117k), download dflash-Qwen3.8-27B-Q4_0.gguf from https://huggingface.co/CaryPalmer/Kintsugi-27B into models/"; fi ;;
  dflash) [ -f "$DRAFTER" ] || { echo "DFlash2 drafter not found: $DRAFTER (set KINTSUGI_DRAFTER, or KINTSUGI_DRAFT=auto)"; exit 1; }; MODE=dflash ;;
  mtp)    MODE=mtp ;;
  off)    MODE=off ;;
  *[!0-9]*|"") echo "KINTSUGI_DRAFT must be auto, dflash, mtp, off or a number"; exit 1 ;;
  *)      MTP_DRAFT=$DRAFT_SET; if [ "$MTP_DRAFT" -gt 0 ]; then MODE=mtp; else MODE=off; fi ;;
esac
HEAD2="$(pick HEAD2 512)"
HEAD2_MIB=0; [ "$HEAD2" -gt 0 ] && HEAD2_MIB=606
# With DFlash2 (draft micro-batch 64): 10,238 MiB at load for the 1,094,346,080-byte drafter (RTX 4070); another drafter
# file moves it by the difference.
DRAFTER_MIB=0
[ "$MODE" = dflash ] && DRAFTER_MIB=$(( 765 + ($(stat -L -c %s "$DRAFTER") - 1094346080) / 1048576 ))
# ---- Vision: the Qwen3.8 projector (mmproj) reads images; an optional download -------------------------------------
# auto: on a card under 16 GB the projector runs on the CPU (it keeps every K/V cell in VRAM; on a 12 GB card the GPU
# projector would leave about 61,000 of 144,000), on 16 GB or more on the GPU (faster image reads).
# On the GPU it takes VRAM for its weights and for the work of one image at the cap (measured on an RTX 4070), so fewer
# K/V cells fit in VRAM; the window stays the same. On the CPU (KINTSUGI_VISION=cpu) it takes almost no VRAM and reads an
# image more slowly.
MMPROJ="$(pick MMPROJ "$ROOT/models/mmproj-Qwen3.8-27B-Q8_0.gguf")"
case "$(pick VISION auto | tr '[:upper:]' '[:lower:]')" in
  auto) if [ ! -f "$MMPROJ" ]; then VISION=off; elif [ "$TOTAL" -ge 15500 ]; then VISION=gpu; else VISION=cpu; fi ;;
  gpu)  [ -f "$MMPROJ" ] || { echo "vision projector not found: $MMPROJ (set KINTSUGI_MMPROJ, or KINTSUGI_VISION=auto)"; exit 1; }; VISION=gpu ;;
  cpu)  [ -f "$MMPROJ" ] || { echo "vision projector not found: $MMPROJ (set KINTSUGI_MMPROJ, or KINTSUGI_VISION=auto)"; exit 1; }; VISION=cpu ;;
  off)  VISION=off ;;
  *)    echo "KINTSUGI_VISION must be auto, gpu, cpu or off"; exit 1 ;;
esac
# DFlash2 does not work with images yet (an image late in a long conversation fails in the drafter): with vision on,
# drafting is MTP + lookup.
if [ "$VISION" != off ] && [ "$MODE" = dflash ]; then
  [ "$DRAFT_SET" = dflash ] && { echo "KINTSUGI_DRAFT=dflash does not work with vision on: set KINTSUGI_VISION=off for DFlash2, or KINTSUGI_DRAFT=auto"; exit 1; }
  MODE=mtp; DRAFTER_MIB=0
  DRAFT_NOTE="note   vision on: MTP + lookup drafting (the DFlash2 drafter does not work with images yet; KINTSUGI_VISION=off uses it)"
fi
# ---- More than one slot (-np N or --parallel N in KINTSUGI_EXTRA): the VRAM of the recurrent state -------------------
# One slot (the default) keeps one copy of the recurrent state (about 150 MiB) and the fast rollback. With N slots and
# drafting, the engine keeps 1 + D copies for each slot (D = the draft size: 7 for DFlash2, 3 for MTP: also 3 for
# KINTSUGI_DRAFT=1 or 2), so that it can roll back rejected draft tokens: about 199 MiB for each copy (measured with
# MTP, v1.2.3: 199 x 4 x N - 245 MiB more than one slot), and with MTP the draft context grows with the slots
# (min(window, 20,736 x N) tokens, about 2 KiB each above 32,768). (Up to v1.2.1 a rollback with 3 or more slots could
# read the copies of another slot, and an answer broke off into unrelated text: found by the NetSphere lab, 2026-11-27.
# v1.2.2 fixes it; LLAMA_RS_MULTI_SEQ_GUARD=1 turns drafting off with more than one slot, as a safety net.)
SLOTS=1
read -r -a SLOT_ARGS <<< "$(pick EXTRA '')"
for ((i = 0; i + 1 < ${#SLOT_ARGS[@]}; i++)); do
  case "${SLOT_ARGS[i]}" in -np|--parallel) case "${SLOT_ARGS[i+1]}" in ''|*[!0-9]*) ;; *) SLOTS="${SLOT_ARGS[i+1]}" ;; esac ;; esac
done
rs_mib() {   # rs_mib SLOTS MODE: VRAM (MiB) of the state copies and the MTP draft context, more than one slot takes
  local n=$1 m=$2 k=1 d r a b
  [ "$n" -gt 1 ] || { echo 0; return; }
  case "$m" in dflash) k=8 ;; mtp) d=$MTP_DRAFT; [ "$d" -lt 3 ] && d=3; k=$((1 + d)) ;; esac
  if [ $k = 1 ]; then r=$((199 * n - 199)); else r=$((199 * k * n - 245)); fi
  if [ "$m" = mtp ]; then
    a=$((20736 * n)); b=$a; [ $a -gt "$CTX" ] && a=$CTX; [ $b -gt 32768 ] && b=32768; [ $a -gt $b ] && r=$((r + (a - b) * 2 / 1024))
  fi
  echo $r
}
RS_MIB=0
if [ "$SLOTS" -gt 1 ]; then
  if [ -n "${LLAMA_RS_MULTI_SEQ_GUARD:-}" ] && [ "${LLAMA_RS_MULTI_SEQ_GUARD}" != 0 ] && [ "$MODE" != off ]; then
    MODE=off; DRAFTER_MIB=0
    DRAFT_NOTE="note   $SLOTS slots (-np $SLOTS) and LLAMA_RS_MULTI_SEQ_GUARD: drafting is off."
  fi
  RS_K=1; [ "$MODE" = dflash ] && RS_K=8; if [ "$MODE" = mtp ]; then RS_K=$MTP_DRAFT; [ "$RS_K" -lt 3 ] && RS_K=3; RS_K=$((1 + RS_K)); fi
  RS_MIB=$(rs_mib "$SLOTS" "$MODE")
  RS_NOTE="note   $SLOTS slots (-np $SLOTS): the recurrent state copies$([ "$MODE" = mtp ] && echo ' and the MTP draft context') take about $RS_MIB MiB more VRAM than one slot ($RS_K $([ $RS_K = 1 ] && echo copy || echo copies) of the state, about 199 MiB each, for each slot)."
fi
IMG_MAX="$(pick IMAGE_MAX_TOKENS 2048)"
# Measured for the 629,247,008-byte Q8_0 projector at a 2048-token cap; another file moves it by the difference.
VISION_MIB=0; [ "$VISION" = gpu ] && VISION_MIB=$(( 852 + ($(stat -L -c %s "$MMPROJ") - 629247008) / 1048576 ))
FIXED=$((9473 + HEAD_MIB - HEAD2_MIB + DRAFTER_MIB + VISION_MIB + RS_MIB))
# The first request adds about 222 MiB once (cuBLAS, kernel code at first use); the warm-up request pays it at start.
# Requests of many new lengths then add up to about 210 MiB (CUDA graphs); the margin covers that. With DFlash2, 128 MiB
# more: Linux needs about 50 MiB more for it than Windows, and the rest keeps the peak 64 MiB or more under the limit.
GROWTH=222; [ "$MODE" = dflash ] && GROWTH=$((222 + 128))
[ "$VISION" = gpu ] && GROWTH=$((GROWTH + 512))
# The driver keeps part of the card for itself ("Reserved" in nvidia-smi -q; 416 MiB on an RTX 4070 with Linux driver 595,
# 272 MiB with Windows). No program can use it: past the rest, an allocation fails (out of memory). Ceiling = the smaller
# of 97.7 % of the card and the card less the reserved part less 8 MiB. If nvidia-smi does not show the reserved part,
# 512 MiB is assumed. KINTSUGI_CEILING_MIB overrides.
RESERVED=$(nvidia-smi -q -d MEMORY -i 0 2> /dev/null | awk '/FB Memory Usage/ { fb = 1; next } fb && /Memory Usage/ { exit } fb && $1 == "Reserved" { print $3; exit }' | tr -dc '0-9')
if [ -z "$RESERVED" ]; then
  RESERVED=512
  echo "note   nvidia-smi does not show the card's reserved memory: 512 MiB assumed (KINTSUGI_CEILING_MIB overrides)"
fi
CEIL_A=$((TOTAL * 977 / 1000)); CEIL_B=$((TOTAL - RESERVED - 8)); [ "$CEIL_B" -lt "$CEIL_A" ] && CEIL_A=$CEIL_B
CEILING="$(pick CEILING_MIB $CEIL_A)"
cells_for() {   # cells_for FIXED: K/V cells that fit in VRAM (staging = one layer's K and V of the cells in system RAM)
  local lim=$TOTAL; [ "$CEILING" -lt "$lim" ] && lim=$CEILING
  local budget=$(( (lim - USED - MARGIN - $1 - GROWTH) * 1048576 - CTX * CELL / 16 ))
  local c=$(( budget * 16 / (CELL * 15) / 256 * 256 ))
  [ "$c" -lt 3328 ] && c=3328
  [ "$c" -gt "$CTX" ] && c=$CTX
  echo "$c"
}
CELLS="$(pick CELLS "$(cells_for $FIXED)")"
[ "$CELLS" -gt "$CTX" ] && CELLS=$CTX
if [ "$CELLS" -lt "$CTX" ] && [ $((CTX % 32768)) -ne 0 ]; then
  OLD=$CTX
  CTX=$(( (CTX + 32767) / 32768 * 32768 ))
  [ "$OLD" -le 262144 ] && [ "$CTX" -gt 262144 ] && CTX=262144
  echo "note   window $OLD rounded up to $CTX (a multiple of 32,768 with the tiered K/V cache)"
  CELLS="$(pick CELLS "$(cells_for $FIXED)")"; [ "$CELLS" -gt "$CTX" ] && CELLS=$CTX
fi
[ "$CELLS" -le 3328 ] && echo "note   only $CELLS K/V cells fit in VRAM: decode reads most of the K/V cache from system RAM (close other programs that use the card)"
# ---- Hand-set cells: the launcher's own count for this card and drafting mode is the safe maximum. Past it, the first
# ---- prompt read can fail with "out of memory" (RTX 3080 Ti with a display, DFlash2, 83,712 cells set by hand: about
# ---- 700 MiB too many). The launcher keeps the value that you set and tells you which setting to lower.
OWN_CELLS=$(cells_for $FIXED)
OWN_MTP=$OWN_CELLS
if [ "$MODE" = dflash ]; then
  G0=$GROWTH; GROWTH=$((GROWTH - 128)); OWN_MTP=$(cells_for $((FIXED - DRAFTER_MIB))); GROWTH=$G0
fi
lower_line() {   # lower_line: which setting to lower, for this card and drafting mode
  if [ "$MODE" = dflash ]; then
    echo "lower KINTSUGI_CELLS to $OWN_CELLS, or set KINTSUGI_DRAFT=mtp (MTP + lookup: at most $OWN_MTP cells)"
  else
    echo "lower KINTSUGI_CELLS to $OWN_CELLS"
  fi
}
if [ -n "$(pick CELLS '')" ] && [ "$CELLS" -gt "$OWN_CELLS" ]; then
  case "$MODE" in dflash) M_TXT="DFlash2 drafting" ;; mtp) M_TXT="MTP + lookup drafting" ;; *) M_TXT="no drafting" ;; esac
  echo "WARN   KINTSUGI_CELLS=$CELLS is more than this card can hold with $M_TXT: the safe maximum is $OWN_CELLS cells (free $((TOTAL - USED)) MiB, ceiling $CEILING, margin $MARGIN). A prompt read can fail with \"out of memory\"."
  echo "       To fix it: $(lower_line). The launcher keeps your value."
fi

# ---- Drafting arguments ----------------------------------------------------------------------------------------------
DRAFT=0; [ "$MODE" = mtp ] && DRAFT=$MTP_DRAFT; [ "$MODE" = dflash ] && DRAFT=7
SPEC=()
if [ "$MODE" = dflash ]; then
  SPEC=(--spec-type draft-dflash -md "$DRAFTER" --spec-draft-n-max 7 -ctkd q4_0 -ctvd q4_0)
elif [ "$DRAFT" -gt 0 ]; then
  TAIL=$DRAFT; [ "$TAIL" -lt 4 ] && TAIL=4
  SPEC=(--spec-type ngram-mod,draft-mtp --spec-draft-n-max "$DRAFT" --spec-draft-n-max-tail "$TAIL"
        -ctkd q8_0 -ctvd q8_0 --spec-lookup-n-max 32 --spec-draft-window 16384)
fi

# ---- Engine switches -------------------------------------------------------------------------------------------------
export GGML_CUDA_BATCH_INVARIANT=1
SET_DFLASH_UB=0; [ "$MODE" = dflash ] && [ -z "${LLAMA_DFLASH_DRAFT_UBATCH:-}" ] && SET_DFLASH_UB=1
[ "$MODE" = dflash ] && export LLAMA_DFLASH_DRAFT_UBATCH="${LLAMA_DFLASH_DRAFT_UBATCH:-64}"
if [ "$DRAFT" -gt 0 ]; then export LLAMA_RS_REPLAY=1 GGML_CUDA_SHARED_POOL=1; export LLAMA_MTP_DRAFT_UBATCH="${LLAMA_MTP_DRAFT_UBATCH:-256}"; fi
export LLAMA_ARG_CHECKPOINT_EVERY_NT=8192
export GGML_CUDA_POOL_RESERVE_MIB="${GGML_CUDA_POOL_RESERVE_MIB:-96}"
# K/V look-ahead (v1.2.5, sb32445): on by default only with the DFlash2 drafter (the measured setup); a user value wins.
AHEAD_USER=0; [ -n "${GGML_CUDA_KV_TIER_STAGING_AHEAD:-}" ] && AHEAD_USER=1
SET_AHEAD=0; if [ "$MODE" = dflash ] && [ $AHEAD_USER = 0 ]; then export GGML_CUDA_KV_TIER_STAGING_AHEAD=16; SET_AHEAD=1; fi
# Turing: a draft check batch of at most 3 tokens (the sampled token and 2 draft tokens) uses the kernels of one token,
# so the output with drafting is equal to the output without drafting (issue #44). A user value (also an empty one) wins.
VERIFY_USER=0; [ -n "${LLAMA_SPEC_VERIFY_MAX_ROWS+x}" ] && VERIFY_USER=1
SET_VERIFY=0; if [ $TURING = 1 ] && [ "$MODE" != off ] && [ $VERIFY_USER = 0 ]; then export LLAMA_SPEC_VERIFY_MAX_ROWS=3; SET_VERIFY=1; fi
export GGML_CUDA_DEDICATED_CEILING_MIB="${GGML_CUDA_DEDICATED_CEILING_MIB:-$CEILING}"
if [ "$HEAD2" -gt 0 ]; then export LLAMA_HEAD2="$HEAD2" LLAMA_HEAD2_TYPE="${LLAMA_HEAD2_TYPE:-q4_0}"; fi
READ="$(pick READ fast)"
if [ -z "${GGML_ESCHA_PREFILL:-}" ]; then
  if [ "$READ" = exact ]; then export GGML_ESCHA_PREFILL=recon; else export GGML_ESCHA_PREFILL=i8; fi
fi
export GGML_ESCHA_I8_MIN_ROWS="${GGML_ESCHA_I8_MIN_ROWS:-256}"
# The default effort of a request; a request can set its own with "reasoning_effort" (below: --reasoning-effort-allow).
if [ "$THINK" = off ]; then
  export LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"reasoning_effort":"'"$EFFORT"'","enable_thinking":false}'
else
  export LLAMA_ARG_CHAT_TEMPLATE_KWARGS='{"reasoning_effort":"'"$EFFORT"'"}'
fi
export LD_LIBRARY_PATH="$CPU_PATH$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"   # the engine and the CUDA runtime libraries are in bin/

KEY_FILE="$(pick KEY_FILE '')"
LISTEN="$(pick HOST 127.0.0.1)"
if [ "$LISTEN" != 127.0.0.1 ] && [ "$LISTEN" != localhost ] && [ -z "$KEY_FILE" ]; then
  echo "WARNING listening on $LISTEN with NO API key: anyone who can reach this computer can use the server (and your GPU). Set KINTSUGI_KEY_FILE to a file with a key."
fi

# ---- Saved conversations: the layer (layer/bonsai_layer.py) runs in front of the server on the client port; the
# ---- server moves to 127.0.0.1:<port + 10000>. It needs Python 3.10 or newer (standard library only).
USE_LAYER=0; [ "$(pick LAYER 1)" = 1 ] && USE_LAYER=1
PY=""
if [ $USE_LAYER = 1 ]; then
  PY="$(command -v python3 || command -v python || true)"
  if [ -z "$PY" ]; then
    echo "note   no python3 in PATH: saved conversations are off (the plain server runs). Install Python 3.10+ to use them, or set KINTSUGI_LAYER=0 to hide this note."
    USE_LAYER=0
  elif ! "$PY" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2> /dev/null; then
    echo "note   saved conversations are off: they need Python 3.10 or newer (the python in PATH is older or does not run). The plain server runs."
    USE_LAYER=0
  fi
fi
# ---- Tool rules: the layer adds layer/tool-rules.txt to the system message of requests that carry tools.
RULES_ARGS=(); RULES_LINE=""
if [ "$RULES" = on ]; then
  RULES_FILE="$ROOT/layer/tool-rules.txt"
  if [ $USE_LAYER = 0 ]; then
    RULES_LINE="note   tool rules are off: they need the layer (KINTSUGI_LAYER=1 and Python 3.10+)"
  elif [ ! -f "$RULES_FILE" ]; then
    echo "tool rules file not found: $RULES_FILE (unpack the bundle again, or set KINTSUGI_TOOL_RULES=off)"; exit 1
  else
    RULES_ARGS=(--system-note "$RULES_FILE")
    RULES_LINE="rules  tool rules on: the layer adds layer/tool-rules.txt (sha256 $(sha256sum "$RULES_FILE" | cut -c1-16)) to the system message of requests with tools; KINTSUGI_TOOL_RULES=off turns them off"
  fi
fi
SERVER_PORT=$PORT
SLOT_DIR=""
if [ $USE_LAYER = 1 ]; then
  SERVER_PORT=$((PORT + 10000))
  SLOT_DIR="$(pick SLOT_SAVE_PATH "$ROOT/slots")"
  [ $DRY = 0 ] && mkdir -p "$SLOT_DIR" && SLOT_DIR="$(cd "$SLOT_DIR" && pwd -P)"
fi
UB="$(pick UB 1024)"
TEMPLATE="$(pick CHAT_TEMPLATE "$ROOT/templates/kintsugi.jinja")"
if [ "$TEMPLATE" != model ] && [ ! -f "$TEMPLATE" ]; then echo "chat template not found: $TEMPLATE (set KINTSUGI_CHAT_TEMPLATE)"; exit 1; fi
SRV_HOST=$LISTEN; [ $USE_LAYER = 1 ] && SRV_HOST=127.0.0.1
ARGS=(-m "$MODEL" -ngl 99 -c "$CTX" -fa on -np 1 -ub "$UB" --fit off --jinja
      -ctk "$KV" -ctv "$KV" --kv-vram-cells "$CELLS" --kq-mask-packed --cache-ram 4096
      --reasoning-budget 20480 -n 24576 --reasoning-budget-message "Now produce the complete answer."
      --reasoning-effort-allow xhigh,medium,low --reasoning-effort-fallback "$EFFORT" --reasoning-max-tokens-floor 24576
      --reasoning-max-tokens-honor 4096
      --host "$SRV_HOST" --port "$SERVER_PORT" ${SPEC[@]+"${SPEC[@]}"})
[ "$TEMPLATE" != model ] && ARGS+=(--chat-template-file "$TEMPLATE")
[ -n "$KEY_FILE" ] && ARGS+=(--api-key-file "$KEY_FILE")
[ -n "$SLOT_DIR" ] && ARGS+=(--slot-save-path "$SLOT_DIR")
[ "$VISION" != off ] && ARGS+=(--mmproj "$MMPROJ" --image-max-tokens "$IMG_MAX")
[ "$VISION" = cpu ] && ARGS+=(--no-mmproj-offload)
EXTRA="$(pick EXTRA '')"
# The model name clients see (/v1/models, the "model" of each reply): "kintsugi", not the model file's path.
ALIAS="$(pick ALIAS kintsugi)"
[[ " $EXTRA " =~ [[:space:]](--alias|-a)[[:space:]] ]] || ARGS+=(--alias "$ALIAS")
[ -n "$EXTRA" ] && read -r -a EXTRA_ARGS <<< "$EXTRA" && ARGS+=("${EXTRA_ARGS[@]}")

echo "Kintsugi-27B"
echo "model  $(basename "$MODEL")"
echo "listen $LISTEN:$PORT$([ $USE_LAYER = 1 ] && echo " (layer; llama-server on 127.0.0.1:$SERVER_PORT)")$([ -n "$KEY_FILE" ] && echo ", API key on")"
if [ "$SLOTS" -gt 1 ]; then
  need_at() {   # need_at SLOTS MODE: VRAM with the fewest K/V cells in VRAM (3,328), the growth and the margin
    local f=$((9473 + HEAD_MIB - HEAD2_MIB + VISION_MIB + $(rs_mib "$1" "$2"))) g=222
    [ "$2" = dflash ] && { f=$((f + DRAFTER_MIB)); g=$((g + 128)); }
    [ "$VISION" = gpu ] && g=$((g + 512))
    echo $(( f + g + MARGIN + (3328 * CELL * 15 / 16 + CTX * CELL / 16) / 1048576 ))
  }
  LIM=$TOTAL; [ "$CEILING" -lt "$LIM" ] && LIM=$CEILING; LIM=$((LIM - USED))
  NEED=$(need_at "$SLOTS" "$MODE")
  if [ "$NEED" -gt "$LIM" ]; then
    ADV=""; MAXN=1
    for ((k = SLOTS - 1; k >= 2; k--)); do [ "$(need_at $k "$MODE")" -le "$LIM" ] && { MAXN=$k; break; }; done
    ADV="-np $MAXN"
    if [ "$MODE" = mtp ] && [ "$CTX" -gt 32768 ]; then C0=$CTX; CTX=32768; [ "$(need_at "$SLOTS" mtp)" -le "$LIM" ] && ADV="$ADV, or KINTSUGI_CTX=32768 (window 32,768)"; CTX=$C0; fi
    [ "$MODE" = dflash ] && [ "$(need_at "$SLOTS" mtp)" -le "$LIM" ] && ADV="$ADV, or KINTSUGI_DRAFT=mtp"
    [ "$(need_at "$SLOTS" off)" -le "$LIM" ] && ADV="$ADV, or KINTSUGI_DRAFT=off (no drafting)"
    echo "WARN   $SLOTS slots with this drafting do not fit this card: they need about $NEED MiB with the fewest K/V cells in VRAM (3,328) and the margin; the limit is $LIM MiB. The load can fail with \"out of memory\". Use $ADV."
  fi
fi
echo "kv     $KV, tiered: cells 0..$CELLS in VRAM, $CELLS..$CTX in system RAM (free $((TOTAL - USED)) MiB, reserved $RESERVED, ceiling $CEILING, fixed $FIXED, growth $GROWTH, margin $MARGIN ($MARGIN_WHY))"
if [ $AHEAD_USER = 1 ]; then echo "ahead  K/V look-ahead GGML_CUDA_KV_TIER_STAGING_AHEAD=$GGML_CUDA_KV_TIER_STAGING_AHEAD (your value; MiB; 0 = off)"
elif [ $SET_AHEAD = 1 ]; then echo "ahead  K/V look-ahead GGML_CUDA_KV_TIER_STAGING_AHEAD=16 (DFlash2; MiB; it works on the K/V cells in system RAM; 0 = off)"
else echo "ahead  K/V look-ahead off (no DFlash2 drafter in use; set GGML_CUDA_KV_TIER_STAGING_AHEAD=16 to try it)"; fi
echo "template $([ "$TEMPLATE" = model ] && echo "the model file's own" || echo "$TEMPLATE")"
[ "$HEAD2" -gt 0 ] && echo "head   two-stage: first stage q4_0 in VRAM, $HEAD2 exact candidates for each row from system RAM"
case "$MODE" in off) SPEC_TXT=off ;; dflash) SPEC_TXT="DFlash2 draft 7 ($(basename "$DRAFTER"))" ;; *) SPEC_TXT="MTP draft $DRAFT + lookup" ;; esac
echo "spec   $SPEC_TXT; thinking $THINK; effort $EFFORT; read $GGML_ESCHA_PREFILL"
[ -n "$DRAFT_NOTE" ] && echo "$DRAFT_NOTE"
if [ $SET_VERIFY = 1 ]; then
  echo "verify Turing card (compute capability 7.5): LLAMA_SPEC_VERIFY_MAX_ROWS=3, a draft check batch has at most 3 tokens, so that the output with drafting is the same as without drafting (issue #44; tested on one card with one slot). The v1.2.5 limit: LLAMA_SPEC_VERIFY_MAX_ROWS=33 (see README.md)$([ "$SLOTS" -gt 1 ] && echo ". With $SLOTS slots one batch can hold the tokens of more than one slot: for equal output use one slot (-np 1)")"
elif [ $TURING = 1 ] && [ "$MODE" != off ]; then
  echo "verify Turing card (compute capability 7.5): LLAMA_SPEC_VERIFY_MAX_ROWS=$LLAMA_SPEC_VERIFY_MAX_ROWS (your value; with no value the launcher sets 3). With a value other than 2 or 3 the output with drafting can differ from the output without drafting (see README.md)"
fi
[ -n "${RS_NOTE:-}" ] && echo "$RS_NOTE"
[ -n "$RULES_LINE" ] && echo "$RULES_LINE"
if [ "$VISION" = off ]; then echo "vision off"; else echo "vision $VISION ($(basename "$MMPROJ")), up to $IMG_MAX tokens per image"; fi
[ "$RESTART_N" -gt 0 ] && echo "restart on: at most $RESTART_N restarts after a server stop (log: logs/restart.log)"
if [ $DRY = 1 ]; then echo "args   ${ARGS[*]}"; exit 0; fi

LOGS="$ROOT/logs"; mkdir -p "$LOGS"
LOG="$LOGS/server-$PORT.log"
write_state() {   # write_state SUPERVISOR_PID: logs/restart-state.json, one key per line
  local f="$LOGS/restart-state.json" i n v first=1
  {
    echo "{"
    echo "  \"version\": 1,"
    echo "  \"id\": \"$STATE_ID\","
    echo "  \"root\": $(json_str "$ROOT"),"
    echo "  \"program\": $(json_str "$BIN/llama-server"),"
    echo "  \"args\": ["
    for ((i = 0; i < ${#ARGS[@]}; i++)); do echo "    $(json_str "${ARGS[i]}")$([ $((i + 1)) -lt ${#ARGS[@]} ] && echo ,)"; done
    echo "  ],"
    echo "  \"env\": {"
    for n in $(compgen -e); do
      v="${!n-}"
      if [ -z "${ENV0[$n]+x}" ] || [ "${ENV0[$n]}" != "$v" ]; then
        [ $first = 1 ] || echo ","
        printf '    %s: %s' "$(json_str "$n")" "$(json_str "$v")"; first=0
      fi
    done
    [ $first = 1 ] || echo
    echo "  },"
    echo "  \"port\": $PORT,"
    echo "  \"server_port\": $SERVER_PORT,"
    echo "  \"log\": $(json_str "$LOG"),"
    echo "  \"restarts\": $RESTART_N,"
    echo "  \"launcher_pid\": $$,"
    echo "  \"launcher_start\": $(json_str "$(proc_start $$)"),"
    echo "  \"used_mib\": $(json_str "$USED"),"
    echo "  \"retry\": $([ -n "${KINTSUGI_DFLASH_RETRIED:-}" ] && echo true || echo false),"
    echo "  \"supervisor_pid\": $1"
    echo "}"
  } > "$f.$$.tmp" && mv -f "$f.$$.tmp" "$f"
}
if [ "$RESTART_N" -gt 0 ]; then
  # DFlash2 -> MTP retry: the old supervisor writes its line and ends first
  # is_sup PID START: PID is still a supervisor of this folder (command line) with that start time
  is_sup() { [ -n "$2" ] && [ "$(proc_start "$1")" = "$2" ] && tr '\0' ' ' 2> /dev/null < "/proc/$1/cmdline" | grep -q -F -- "$ROOT/start-server.sh --supervise "; }
  OLD_SUP="$(state_get "$LOGS/restart-state.json" supervisor_pid 2> /dev/null)"
  if [ -n "$OLD_SUP" ] && [ "$OLD_SUP" != 0 ]; then
    T_OLD="$(proc_start "$OLD_SUP")"
    for i in $(seq 1 75); do kill -0 "$OLD_SUP" 2> /dev/null || break; sleep 0.2; done
    is_sup "$OLD_SUP" "$T_OLD" && kill -9 "$OLD_SUP" 2> /dev/null
  fi
  STATE_ID="$(date +%s%N)-$$-$RANDOM"
  write_state 0
  setsid bash "$ROOT/start-server.sh" --supervise "$LOGS/restart-state.json" < /dev/null >> "$LOGS/supervisor.log" 2>&1 &
  SUP=$!
  write_state "$SUP"
  # wait for server.pid while the supervisor runs, up to 60 s
  SP=""; LIM_S=60; [[ "$(pick TEST_RESTART_PID_S '')" =~ ^[0-9]+$ ]] && LIM_S="$(pick TEST_RESTART_PID_S '')"   # test hook
  T_SUP=""; T0_PID=$(date +%s)
  while :; do
    SP="$(tr -dc '0-9' 2> /dev/null < "$LOGS/server.pid")"; [ -n "$SP" ] && break
    T_SUP="$(proc_start "$SUP")"   # the last start time seen while it ran (the kill below checks it)
    [ -n "$T_SUP" ] && [ $(( $(date +%s) - T0_PID )) -lt "$LIM_S" ] || break
    sleep 0.1
  done
  if [ -z "$SP" ]; then
    # no server pid: stop the supervisor and every server of this folder (the supervisor can have started one)
    echo start-server.sh 2> /dev/null > "$LOGS/restart.stop"
    is_sup "$SUP" "$T_SUP" && kill -9 "$SUP" 2> /dev/null
    for d in /proc/[0-9]*; do
      [ "$(readlink "$d/exe" 2> /dev/null)" = "$BIN/llama-server" ] || continue
      kill "${d#/proc/}" 2> /dev/null
      for i in $(seq 1 30); do kill -0 "${d#/proc/}" 2> /dev/null || break; sleep 0.5; done
      kill -9 "${d#/proc/}" 2> /dev/null
    done
    echo "supervisor did not start the server in $LIM_S s (log: $LOGS/supervisor.log); the server and the supervisor of this folder are stopped. To start without the restart option, set KINTSUGI_RESTART=0"
    exit 1
  fi
  SP_START="$(proc_start "$SP")"
else
setsid nohup "$BIN/llama-server" "${ARGS[@]}" > "$LOG.out" 2> "$LOG" < /dev/null &
SP=$!
fi
echo "$SP" > "$LOGS/server-$PORT.pid"
echo "pid    $SP   log $LOG"
LAYER_LOG="$LOGS/layer-$PORT.log"
if [ $USE_LAYER = 1 ]; then
  LAYER_KEY=""; [ -n "$KEY_FILE" ] && LAYER_KEY="$(tr -d '\r\n' < "$KEY_FILE")"
  BONSAI_SLOT_SAVE_PATH="$SLOT_DIR" BONSAI_SLOT_CACHE_GB="$(pick SLOT_CACHE_GB 20)" BONSAI_SLOT_CACHE_AFTER=1 BONSAI_LAYER_KEY="$LAYER_KEY" \
    setsid nohup "$PY" "$ROOT/layer/bonsai_layer.py" --host "$LISTEN" --port "$PORT" --upstream "http://127.0.0.1:$SERVER_PORT" \
      --no-interpreter --no-cards --no-lint --no-example-check --no-finish-note --no-input-file --no-strip-stray-tags \
      ${RULES_ARGS[@]+"${RULES_ARGS[@]}"} \
      > "$LAYER_LOG.out" 2> "$LAYER_LOG" < /dev/null &
  LP=$!
  echo "$LP" > "$LOGS/layer-$PORT.pid"
  echo "layer  pid $LP   log $LAYER_LOG   clients use :$PORT; saved conversations in $SLOT_DIR"
fi
echo "stop   $ROOT/stop.sh"
alive() { kill -0 "$1" 2> /dev/null; }
SP_T0=$(date +%s)
not_started() {   # not_started: the server stopped within 15 s with an empty log (it never ran: a loader or CPU fault)
  local n=0 f
  for f in "$LOG" "$LOG.out"; do [ -f "$f" ] && n=$((n + $(stat -c %s "$f" 2> /dev/null || echo 1))); done
  [ "$n" = 0 ] && [ $(( $(date +%s) - SP_T0 )) -lt 15 ]
}
exit_status() {   # restart option: the server's exit status, as the supervisor wrote it in logs/server-exit.txt
  local i w
  for i in $(seq 1 30); do
    read -r -a w 2> /dev/null < "$LOGS/server-exit.txt" && [ "${w[0]:-}" = "$SP" ] && { echo "${w[1]}"; return; }
    sleep 0.1
  done
  echo unknown
}
not_started_message() {
  local st=0
  if [ "$RESTART_N" -gt 0 ]; then st="$(exit_status)"; else
  wait "$SP" 2> /dev/null; st=$?
  fi
  echo "the process did not start (log 0 bytes, it stopped at once, exit status $st)"
  if [ "$st" = 132 ]; then
    if [ "$CPU_LIB" = avx ]; then echo "  132 = illegal instruction: the AVX library is in use, so this CPU lacks AVX or F16C."
    else echo "  132 = illegal instruction: this CPU lacks an instruction of the CPU library in bin/. Start again with KINTSUGI_CPU=avx (the AVX + F16C library)."; fi
  fi
}
stop_both() {   # stop the server and the layer, then wait until they are gone
  local x i
  for x in ${LP:-} $SP; do alive "$x" && ours_pid "$x" && kill "$x" 2> /dev/null; done
  for i in $(seq 1 30); do alive "$SP" || { [ -n "${LP:-}" ] && alive "$LP"; } || break; sleep 1; done
  for x in ${LP:-} $SP; do alive "$x" && ours_pid "$x" && kill -9 "$x" 2> /dev/null; done
}
# DFlash2 -> MTP, once: when DFlash2 was chosen automatically (KINTSUGI_DRAFT=auto) and the server stops during the load
# or the warm-up request fails, keep that log, stop the server (and the layer) and start again with MTP + lookup
# drafting. KINTSUGI_DRAFT=dflash fails instead. Only with --wait (the warm-up needs it).
retry_mtp() {   # retry_mtp <why>: returns only when no retry applies
  [ "$MODE" = dflash ] && [ "$DRAFT_SET" = auto ] && [ -z "${KINTSUGI_DFLASH_RETRIED:-}" ] || return 0
  local fail="${LOG%.log}.dflash-failed.log" i
  cp -f "$LOG" "$fail" 2> /dev/null
  echo "note   DFlash2 start failed ($1): starting again once with MTP + lookup drafting (KINTSUGI_DRAFT=mtp skips DFlash2)."
  echo "       Please report it with your card, driver and the log $fail at https://github.com/professorpalmer/Kintsugi-27B/issues"
  grep -a -i -E "out of memory|cudaMalloc|failed to allocate|CUDA error|error|failed|abort" "$LOG" 2> /dev/null | tail -6 | cut -c1-240 | sed "s/^/  log  /"
  stop_both
  # the driver frees the memory of a stopped process a moment later; the cell count of the retry reads the free VRAM
  gpu_free_wait "$USED"
  [ "$SET_DFLASH_UB" = 1 ] && unset LLAMA_DFLASH_DRAFT_UBATCH
  [ "$SET_AHEAD" = 1 ] && unset GGML_CUDA_KV_TIER_STAGING_AHEAD
  [ "$SET_VERIFY" = 1 ] && unset LLAMA_SPEC_VERIFY_MAX_ROWS
  if [ "$RESTART_N" -gt 0 ]; then
    # restart option: the supervisor has written server-exit.txt; the retry start deletes it, which tells the
    # supervisor that this is the DFlash2 -> MTP retry (its line in restart.log says so)
    for i in $(seq 1 100); do [ -f "$LOGS/server-exit.txt" ] && break; sleep 0.1; done
  fi
  exec env KINTSUGI_DRAFT=mtp KINTSUGI_DFLASH_RETRIED=1 bash "$ROOT/start-server.sh" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}
}
if [ $WAIT = 0 ]; then
  # No wait for the load: the engine writes its GPU set-up to the log before the model load starts.
  for i in $(seq 1 60); do
    { ! alive "$SP" || grep -q -F 'load_model: loading model' "$LOG" 2> /dev/null; } && break
    sleep 1
  done
  M="$(no_gpu_message "$LOG")"; [ -n "$M" ] && stop_no_gpu "$M"
  if ! alive "$SP"; then
    [ -n "$LP" ] && kill "$LP" 2> /dev/null   # do not leave the layer running with no server behind it
    if not_started; then not_started_message; exit 1; fi
    echo "server stopped during load: see $LOG"; tail -n 3 "$LOG" | sed 's/^/  /'; exit 1
  fi
  exit 0
fi
AUTH=(); [ -n "$KEY_FILE" ] && AUTH=(-H "Authorization: Bearer $(tr -d '\r\n' < "$KEY_FILE")")
for i in $(seq 1 150); do
  if curl -sf -m 3 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
    M="$(no_gpu_message "$LOG")"; [ -n "$M" ] && stop_no_gpu "$M"
    # Warm-up request (about 1,340 tokens in, 8 out; more with KINTSUGI_UB above 1024, so that the prompt fills one full
    # micro-batch): the engine takes its first-use memory and its prompt-read buffers now, so the VRAM printed below is
    # the peak, and a shortage shows here and not at the first request.
    NWARM=$((UB / 11 + 16)); [ "$NWARM" -lt 110 ] && NWARM=110
    TEXT="$(for n in $(seq 1 $NWARM); do printf 'Entry %d of the log has nothing to report. ' "$n"; done)"
    BODY="{\"model\":\"warmup\",\"max_tokens\":8,\"temperature\":0,\"cache_prompt\":false,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"${TEXT}Say OK.\"}]}"
    T0=$(date +%s.%N)
    WARM_OK=1
    curl -sf -m 600 ${AUTH[@]+"${AUTH[@]}"} -H 'Content-Type: application/json' -d "$BODY" "http://127.0.0.1:$PORT/v1/chat/completions" > /dev/null || WARM_OK=0
    sleep 0.5
    if [ $WARM_OK = 0 ] || ! alive "$SP"; then
      if alive "$SP"; then retry_mtp "the warm-up request failed"; else retry_mtp "the server stopped during the warm-up request"; fi
      OOM=0; grep -a -q -i -E "out of memory|failed to allocate" "$LOG" 2> /dev/null && OOM=1
      if [ "$MODE" = dflash ] && [ "$DRAFT_SET" = dflash ]; then
        # KINTSUGI_DRAFT=dflash: no fallback to MTP and no "ready"; keep the log, stop the server, exit 1
        FAIL="${LOG%.log}.dflash-failed.log"; cp -f "$LOG" "$FAIL" 2> /dev/null
        echo "note   the warm-up request failed with KINTSUGI_DRAFT=dflash (no fallback to MTP when DFlash2 is set). Log kept: $FAIL"
        grep -a -i -E "out of memory|cudaMalloc|failed to allocate|CUDA error|error|failed|abort" "$LOG" 2> /dev/null | tail -6 | cut -c1-240 | sed "s/^/  log  /"
        [ $OOM = 1 ] && echo "VRAM   the server is short of VRAM with DFlash2 (out of memory). To fix it: $(lower_line)."
        stop_both
        echo "stopped: the server is not ready (the server and the layer are stopped)"
        exit 1
      fi
      echo "note   the warm-up request failed"
      [ $OOM = 1 ] && echo "VRAM   the server is short of VRAM (out of memory in $LOG): requests will fail. Stop it ($ROOT/stop.sh), then $(lower_line)."
      alive "$SP" || { echo "server stopped after the warm-up request: see $LOG"; exit 1; }
    fi
    T1=$(date +%s.%N)
    VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc '0-9')
    PROC=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2> /dev/null | awk -F', *' -v p="$SP" '$1 == p { print $2 }')
    echo "warm   $(awk -v a="$T0" -v b="$T1" 'BEGIN { printf "%.1f", b - a }') s; VRAM $VRAM MiB (ceiling $CEILING), server process ${PROC:-?} MiB"
    # Linux has no silent move of GPU memory to system RAM (an allocation that does not fit fails); the engine's own
    # spill lines are still checked.
    if grep -q 'memory_guard: spill' "$LOG" 2> /dev/null; then
      echo "SPILL  the engine reports GPU memory in system RAM: start again with a larger KINTSUGI_MARGIN (now $MARGIN) or fewer KINTSUGI_CELLS (now $CELLS)."
    fi
    [ "$RESTART_N" -gt 0 ] && write_atomic "$LOGS/supervisor.ready" "$(iso_time)"   # restarts from now on
    echo "ready  http://127.0.0.1:$PORT/v1"
    exit 0
  fi
  if ! alive "$SP"; then
    M="$(no_gpu_message "$LOG")"; [ -n "$M" ] && stop_no_gpu "$M"
    if not_started; then   # the same cause would stop a DFlash2 -> MTP retry too: no retry
      [ -n "$LP" ] && kill "$LP" 2> /dev/null
      not_started_message; exit 1
    fi
    retry_mtp "the server stopped during the load"
    [ -n "$LP" ] && kill "$LP" 2> /dev/null   # do not leave the layer running with no server behind it
    echo "server stopped during load: see $LOG"; tail -n 3 "$LOG" | sed 's/^/  /'; exit 1
  fi
  if [ -n "$LP" ] && ! alive "$LP"; then echo "layer stopped: see $LAYER_LOG"; exit 1; fi
  sleep 2
done
echo "not ready after 300 s: see $LOG"
exit 1
