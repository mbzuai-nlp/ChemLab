#!/bin/bash
# nocard.sh CMD [ARG ...] : runs a program that needs no card so that it never opens the card driver.  `source rua/rl_lab/nocard.sh` does the same for a script.
# CUDA_VISIBLE_DEVICES="" alone is not enough: importing warp (isaaclab, matterix_tasks) still opened /dev/nvidiactl, nvidia-uvm and all eight cards (strace)
# and stood in the driver's queue for up to 140 s, before run4's own calls.  Four small libraries under the driver's names (suite_nocard.c) say "no card here" instead:
# the same import then opened none of them (strace).  Not for a simulator, a ray program with a card, or a server.
_no=${SUITE_STORE:-}
[ -n "$_no" ] || { _no=${RUA_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rua}/suite; }          # one store on this machine
_no=$_no/nocard; _src=$(dirname "$(realpath "${BASH_SOURCE[0]}")")/suite_nocard.c
mkdir -p "$_no" 2>/dev/null; _all=
for _n in libcuda.so.1 libcuda.so libnvidia-ml.so.1 libnvidia-ml.so; do
  if [ ! -s "$_no/$_n" ]; then
    _d=; case $_n in *-ml*) _d=-DNVML;; esac
    gcc -O2 $_d -shared -fPIC "-Wl,-soname,$_n" -o "$_no/$_n.$$" "$_src" 2>/dev/null && mv -f "$_no/$_n.$$" "$_no/$_n"
  fi
  [ -s "$_no/$_n" ] && _all="$_all${_all:+ }$_no/$_n"
done
[ -n "$_all" ] || echo "nocard: the stand-ins for the card driver could not be built; only CUDA_VISIBLE_DEVICES is empty" >&2
export CUDA_VISIBLE_DEVICES="" LD_PRELOAD="$_all${LD_PRELOAD:+ $LD_PRELOAD}"
unset _no _src _all _n _d
[ "${BASH_SOURCE[0]}" != "$0" ] || exec "$@"
