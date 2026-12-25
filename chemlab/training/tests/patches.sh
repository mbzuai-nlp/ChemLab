#!/usr/bin/env bash
# patches/apply.sh on a made-up folder: two patches of the same lines go in one after the other; a second run finds both; CHECK_ONLY
# changes nothing and names the missing one; a patch that does not fit ends with 1.   bash tests/patches.sh
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
ok=1
check() { if eval "$2"; then printf '%-80s OK\n' "$1"; else printf '%-80s FAIL\n' "$1"; ok=0; fi; }

mkdir -p "$W/orig/pkg" "$W/pa/pkg" "$W/pb/pkg" "$W/p"
printf 'line1\nline2\nline3\nline4\nline5\n' > "$W/orig/pkg/m.py"
printf 'line1\nline2\nA1\nA2\nline3\nline4\nline5\n' > "$W/pa/pkg/m.py"           # A: inserts A1 A2
printf 'line1\nline2\nA1\nB1\nA2b\nline3\nline4\nline5\n' > "$W/pb/pkg/m.py"     # B: edits A's lines
(cd "$W" && diff -u orig/pkg/m.py pa/pkg/m.py | sed '1s#^--- orig/#--- a/#; 2s#^+++ pa/#+++ b/#' > p/A.patch
          diff -u pa/pkg/m.py pb/pkg/m.py | sed '1s#^--- pa/#--- a/#; 2s#^+++ pb/#+++ b/#' > p/B.patch)
printf -- '--- a/pkg/m.py\n+++ b/pkg/m.py\n@@ -1,3 +1,3 @@\n gone1\n-gone2\n+new2\n gone3\n' > "$W/p/D.patch"

APPLY_SH_LIB=1 source "$HERE/patches/apply.sh"
set +e
PATCH_DIR=$W/p
mkdir -p "$W/root/pkg"; cp "$W/orig/pkg/m.py" "$W/root/pkg/m.py"; ROOT_V=$W/root
PATCHES=(A.patch:V B.patch:V)

out=$(apply_all 2>&1); rc=$?
check "fresh root: A and B applied" '[ $rc = 0 ] && grep -q "A.patch: applied" <<<"$out" && grep -q "B.patch: applied" <<<"$out"'
check "fresh root: file equals A+B" 'cmp -s "$W/root/pkg/m.py" "$W/pb/pkg/m.py"'
out=$(apply_all 2>&1); rc=$?
check "second run: A already applied under the later stacked patch" '[ $rc = 0 ] && grep -q "A.patch: already applied (under later stacked patches)" <<<"$out"'
check "second run: B already applied, file unchanged" 'grep -q "B.patch: already applied$" <<<"$out" && cmp -s "$W/root/pkg/m.py" "$W/pb/pkg/m.py"'
check "the check left no temp copies in the root" '[ "$(find "$W/root" -type f | wc -l)" = 1 ]'

cp "$W/pa/pkg/m.py" "$W/root/pkg/m.py"
out=$(CHECK_ONLY=1 apply_all 2>&1); rc=$?
check "CHECK_ONLY with A only: B NOT applied, exit 1, file untouched" '[ $rc = 1 ] && grep -q "B.patch: NOT applied" <<<"$out" && cmp -s "$W/root/pkg/m.py" "$W/pa/pkg/m.py"'

cp "$W/pb/pkg/m.py" "$W/root/pkg/m.py"
PATCHES=(A.patch:V B.patch:V D.patch:V)
out=$(apply_all 2>&1); rc=$?
check "a patch whose context is gone: does NOT apply, exit 1" '[ $rc = 1 ] && grep -q "D.patch: does NOT apply" <<<"$out"'
PATCHES=(D.patch:V A.patch:V B.patch:V)
out=$(apply_all 2>&1); rc=$?
check "a non-applying earlier patch is not excused by later ones" '[ $rc = 1 ] && grep -q "D.patch: does NOT apply" <<<"$out"'
[ $ok = 1 ] && echo "ALL OK" || { echo "SOME FAILED"; exit 1; }
