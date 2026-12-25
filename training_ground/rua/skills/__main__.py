import sys

from . import cards

if "--write-cards" in sys.argv:
    print("written", cards.write(), "files")
elif "--check" in sys.argv:
    bad = cards.stale()
    print("\n".join(bad) if bad else "cards are current")
    sys.exit(1 if bad else 0)
else:
    print(cards.index())
