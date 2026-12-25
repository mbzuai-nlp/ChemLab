#!/bin/bash
# freeze_code.sh RUN : a fixed copy of the code for one training run, RUN/code/{rua,robot_harness,third_party}.  The loop, the simulators, the
# drivers, the policy server and the picture programs of that run are started from the copy, so an edit in the live folder never
# reaches a running training (12-22: hosts started while a file changed ran with half old, half new code).
#   rua/rl_lab/freeze_code.sh RUN ; then  cd RUN/code  and start everything with rua/rl_lab/... from there
# In the copy the live folder's absolute path is rewritten to the copy's, except in rua/isaac/*.py (the simulator's code identity is their
# content); rua/results is a link to the live results (read only).
set -euo pipefail
SRC=$(cd "$(dirname "$(realpath "$0")")/../.." && pwd); RUN=$(realpath -m "${1:?RUN}"); DST=$RUN/code
[ -e "$DST" ] && { echo "exists already: $DST"; exit 1; }
mkdir -p "$DST"
for d in rua robot_harness third_party; do
  [ -d "$SRC/$d" ] && rsync -a --exclude /rua/results --exclude /rua/_parked --exclude __pycache__ --exclude '*.bak*' --exclude '*.lock' "$SRC/$d" "$DST/"
done
[ -d "$SRC/bench" ] && ln -s "$SRC/bench" "$DST/bench"
# (nothing found = a tree that names itself nowhere, as on another machine: not a fault; 12-23 it ended here without a word)
# the live path, not followed by a letter, digit, '-' or '_' (…-ckpt is another folder)
{ grep -rlIE "$SRC([^-A-Za-z0-9_]|\$)" "$DST/rua" "$DST/robot_harness" "$DST/third_party" --include='*.py' --include='*.sh' --include='*.json' 2>/dev/null || true; } \
  | { grep -vE "^$DST/rua/isaac/[^/]*\.py$" || true; } | xargs -r -d '\n' sed -i -E "s#$SRC([^-A-Za-z0-9_]|\$)#$DST\1#g"
( cd "$DST" && find rua robot_harness third_party -type f \( -name '*.py' -o -name '*.sh' \) -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16 ) > "$DST/CODE_ID"
# the labs beside the copy, so that a program started from it by hand finds them too
. "$SRC/rua/where.sh"; [ -e "$RUN/lab" ] || ln -s "$(realpath -m "$CHEMLAB_LAB")" "$RUN/lab"
echo "$DST code $(cat "$DST/CODE_ID") $(du -sh --exclude results "$DST" | cut -f1)"
