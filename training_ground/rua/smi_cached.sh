#!/bin/bash
# smi_cached.sh NVIDIA_SMI_ARGS... : the output of `nvidia-smi ARGS`, shared by all our callers (12-15 22:56: 40 holders x one call
# every few s made the driver serialise the calls: 12-80 s per call, 42 processes in D state).
# One cache file per argument list in SMI_CACHE_DIR.  The file is used if it is at most SMI_CACHE_MAX_S (10) s old, counted from the
# START of the call that wrote it; otherwise ONE caller refreshes it with one real call under flock and the others wait for that result
# (then read it).  Exit 0 = output printed.  Any failure (lock not had within SMI_CACHE_LOCK_S, nvidia-smi failed, cache dir not
# writable) prints NOTHING and exits non-zero: the caller then runs nvidia-smi itself.  Decisions stay with the callers.
D=${SMI_CACHE_DIR:-${RUA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rua}/smi}
MAX=${SMI_CACHE_MAX_S:-45}          # 12-23 19:37: 10 -> 45, smi_keeper.py writes every 3 s; when the driver itself is held up, 60 watchdogs asking it make it worse
LOCK_S=${SMI_CACHE_LOCK_S:-120}
NV=${SMI_CACHE_NVIDIA_SMI:-nvidia-smi}          # tests only: a fake nvidia-smi
[ $# -gt 0 ] || exit 2
mkdir -p "$D" 2>/dev/null || exit 3
K=$(printf '%s\n' "$@" | md5sum | cut -c1-16)
F=$D/$K.out
fresh() { [ -f "$F" ] && [ $(( $(date +%s) - $(stat -c %Y "$F" 2>/dev/null || echo 0) )) -le "$MAX" ]; }
show() { local o; o=$(cat "$F" 2>/dev/null) || return 1; printf '%s' "$o"; [ -n "$o" ] && echo; return 0; }
if fresh; then show && exit 0; fi
exec 7>>"$D/$K.lock" || exit 4
flock -w "$LOCK_S" 7 || { [ $(( $(date +%s) - $(stat -c %Y "$F" 2>/dev/null || echo 0) )) -le 600 ] && show && exit 0; exit 5; }          # 12-23 19:37: the last known numbers rather than one more call in the queue
if fresh; then show && exit 0; fi                # another caller refreshed it while we waited
t0=$(date +%s); tmp=$(mktemp "$D/$K.XXXXXX") || exit 6
if "$NV" "$@" > "$tmp" 2>/dev/null; then
  touch -d "@$t0" "$tmp" && mv -f "$tmp" "$F" && show && exit 0
fi
rm -f "$tmp"; exit 7
