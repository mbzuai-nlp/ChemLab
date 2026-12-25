#!/usr/bin/env bash
# Put the patches this training needs into the veRL that belongs to VERL_PY; a patch that is in already is left alone.
#   verl_empty_microbatch_guard.patch   a small batch without a single valid token gives loss 0 instead of an error
#   verl_no_stale_drop_tag.patch        groups with the tag CHEMLAB_NO_STALE_DROP_TAG are never dropped as too old (off by default)
#   verl_ppo_num_mini_batches.patch     CHEMLAB_PPO_NUM_MINI_BATCHES=K: K equal updates a step, shuffled anew each step
#   verl_inflight_topup.patch           CHEMLAB_TARGET_INFLIGHT_GROUPS=N: keep N groups registered (off by default)
#   verl_tq_level_tag.patch             the level of a row's task travels with it, for chemlab_sampler.py
#   verl_kind_refill.patch              new groups start while a step waits (chemlab_sampler.py: inflight_l4, inflight_other)
#   verl_metric_uneven_dp.patch         metrics of cards with a different number of small batches can be added up
#   verl_resume_lr_from_config.patch    CHEMLAB_RESUME_LR_FROM_CONFIG=1: after a resume the learning rate of the config holds
#   verl_rollout_state_file.patch       CHEMLAB_ROLLOUT_STATE_FILE: a file says whether the SGLang servers are awake (time limits)
# Made for veRL f4fb2b6.  Each patch is our change of a file of veRL (Apache-2.0, see NOTICE.txt and LICENSE-veRL.txt).
#
# Several patches change the same file one after the other.  Once a later one is in, an earlier one can no longer be taken out by
# itself.  So when a patch fits neither way, the check copies its files to a temporary folder, takes the later patches out
# there, and calls the patch applied when it can then be taken out too.  The check itself never changes veRL.
#   VERL_PY=.../python apply.sh                  put them in
#   CHECK_ONLY=1 VERL_PY=.../python apply.sh     only report; ends with 1 when one is missing or does not fit
#   APPLY_SH_LIB=1 source apply.sh               only the functions (tests/patches.sh)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# patch file : root key (V = the folder that holds the package verl), in the order they go in
PATCHES=(verl_empty_microbatch_guard.patch:V verl_no_stale_drop_tag.patch:V verl_ppo_num_mini_batches.patch:V
         verl_inflight_topup.patch:V verl_tq_level_tag.patch:V verl_kind_refill.patch:V verl_metric_uneven_dp.patch:V
         verl_resume_lr_from_config.patch:V verl_rollout_state_file.patch:V)

patch_files() {   # the target files of a unified diff (relative to its -p1 root)
  sed -n 's#^+++ [ab]/\([^[:space:]]*\).*#\1#p' "$1" | sort -u
}

root_of() {       # root key -> folder
  case $1 in V) echo "$ROOT_V" ;; *) echo "unknown root key $1" >&2; return 1 ;; esac
}

# applied_under_later IDX: 0 when PATCHES[IDX] is in, with later patches on the same root stacked on top of it
applied_under_later() {
  local idx=$1 p key root tmp i j f
  p=${PATCHES[$idx]%%:*}; key=${PATCHES[$idx]##*:}; root=$(root_of "$key")
  tmp=$(mktemp -d)
  for ((i = idx; i < ${#PATCHES[@]}; i++)); do
    [ "${PATCHES[$i]##*:}" = "$key" ] || continue
    while read -r f; do
      [ -n "$f" ] && [ -f "$root/$f" ] && [ ! -e "$tmp/$f" ] && { mkdir -p "$tmp/$(dirname "$f")"; cp -p "$root/$f" "$tmp/$f"; }
    done < <(patch_files "$PATCH_DIR/${PATCHES[$i]%%:*}")
  done
  for ((j = ${#PATCHES[@]} - 1; j > idx; j--)); do
    [ "${PATCHES[$j]##*:}" = "$key" ] || continue
    if patch -d "$tmp" -p1 -R --dry-run -s -f < "$PATCH_DIR/${PATCHES[$j]%%:*}" >/dev/null 2>&1; then
      patch -d "$tmp" -p1 -R -s -f --no-backup-if-mismatch < "$PATCH_DIR/${PATCHES[$j]%%:*}" >/dev/null 2>&1 || true
    fi
  done
  local rc=1
  patch -d "$tmp" -p1 -R --dry-run -s -f < "$PATCH_DIR/$p" >/dev/null 2>&1 && rc=0
  rm -rf "$tmp"
  return $rc
}

apply_one() {     # IDX -> prints the state; applies the patch unless CHECK_ONLY=1; non-zero on a patch that does not apply
  local idx=$1 p key root
  p=${PATCHES[$idx]%%:*}; key=${PATCHES[$idx]##*:}; root=$(root_of "$key")
  if patch -d "$root" -p1 -R --dry-run -s -f < "$PATCH_DIR/$p" >/dev/null 2>&1; then
    echo "patch $p: already applied"
  elif patch -d "$root" -p1 --dry-run -s -f < "$PATCH_DIR/$p" >/dev/null 2>&1; then
    if [ "${CHECK_ONLY:-0}" = 1 ]; then
      echo "patch $p: NOT applied (CHECK_ONLY)"; return 1
    fi
    patch -d "$root" -p1 -s -f < "$PATCH_DIR/$p" && echo "patch $p: applied"
  elif applied_under_later "$idx"; then
    echo "patch $p: already applied (under later stacked patches)"
  else
    echo "patch $p: does NOT apply to $root (another version of veRL, or changed otherwise?)" >&2; return 1
  fi
}

apply_all() {
  local i rc=0
  for ((i = 0; i < ${#PATCHES[@]}; i++)); do
    apply_one "$i" || { rc=1; [ "${CHECK_ONLY:-0}" = 1 ] || return 1; }
  done
  return $rc
}

if [ "${APPLY_SH_LIB:-0}" = 1 ]; then
  return 0 2>/dev/null || exit 0
fi
VERL_PY=${VERL_PY:?the Python of veRL, see install.sh}
PATCH_DIR=$HERE
ROOT_V=$("$VERL_PY" -c "import verl, os; print(os.path.dirname(os.path.dirname(verl.__file__)))")
apply_all
