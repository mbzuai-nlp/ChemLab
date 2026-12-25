"""A scripted stand-in for a CLI agent (cli backend smoke test): it looks around through labsh, then submits."""
import subprocess

for c in ("chemlab robot status", "chemlab list | head -20", "chemlab robot stations", "chemlab robot goto bench"):
    p = subprocess.run(['labsh', c], capture_output=True, text=True)
    print('$ labsh %r -> exit %d\n%s' % (c, p.returncode, p.stdout[-600:]), flush=True)
print(subprocess.run(['labsubmit'], capture_output=True, text=True).stdout)
