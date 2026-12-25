#!/bin/bash
# Which H200 cards RUA work may use NOW (rules by start time, rua/gpu_policy.tsv).  Every launcher of ours that puts a
# process on a card asks here first: the Isaac guard, the host pool, the H200 detector, the local Qwen server.
#   gpu_policy.sh list            -> "4 5 6 7"   (exit 3 and nothing printed when no rule can be read: callers must refuse)
#   gpu_policy.sh csv             -> "4,5,6,7"
#   gpu_policy.sh allowed CARD    -> exit 0 when CARD may be used now, 1 when not, 3 when no rule can be read
#   gpu_policy.sh rule            -> the rule line in force
# Tests only (RUA_GPU_POLICY_TEST=1): RUA_GPU_POLICY_FILE (schedule file), RUA_GPU_POLICY_NOW ("YYYY-MM-DD HH:MM:SS").
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILE=$HERE/gpu_policy.tsv
NOW=$(date '+%F %T')
if [ "${RUA_GPU_POLICY_TEST:-0}" = 1 ]; then FILE=${RUA_GPU_POLICY_FILE:-$FILE}; NOW=${RUA_GPU_POLICY_NOW:-$NOW}; fi
[ -r "$FILE" ] || { echo "gpu_policy: cannot read $FILE" >&2; exit 3; }
RULE=$(awk -F'\t' -v now="$NOW" '/^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\t/ { if ($1 <= now && $1 >= best) { best=$1; line=$0 } } END { if (line != "") print line }' "$FILE")
[ -n "$RULE" ] || { echo "gpu_policy: no rule in force at $NOW" >&2; exit 3; }
CARDS=$(printf '%s' "$RULE" | cut -f2 | tr -s ' ' | sed 's/^ //; s/ $//')
case "$CARDS" in ''|*[!0-9\ ]*) echo "gpu_policy: bad card list in rule '$RULE'" >&2; exit 3 ;; esac
case "${1:-list}" in
  list) echo "$CARDS" ;;
  csv) echo "$CARDS" | tr ' ' ',' ;;
  rule) echo "$RULE" ;;
  allowed)
    case "${2:-}" in ''|*[!0-9]*) echo "gpu_policy: allowed needs a card index" >&2; exit 1 ;; esac
    for c in $CARDS; do [ "$c" = "$2" ] && exit 0; done; exit 1 ;;
  *) echo "usage: gpu_policy.sh list|csv|rule|allowed CARD" >&2; exit 1 ;;
esac
