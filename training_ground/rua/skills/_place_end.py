"""HOST2_PLACE_AT_END=1 (default 0): what the judge of an uncap and a recap reads of the container's place, said as it reads it.

The card said "still at the place where it stood": 31 of 31 tries at the 100 mL bottle in the balance (ester k 73) worked at the mouth inside the balance, where no hand has room, none took the bottle out.  The judge compares
the place at the end of the step with the place at its beginning and nothing between (uncap/judge.py kept(): "moved"); by hand the bottle went out, the cap on, the bottle back: OK.
Read when the cards are built, in the simulator and in the driver alike."""
import os

ON = os.environ.get("HOST2_PLACE_AT_END", "0") == "1"
AT = "at the end at the place where it stood" if ON else "still at the place where it stood"
READ = "the place is read when the step ends, not on the way" if ON else ""
