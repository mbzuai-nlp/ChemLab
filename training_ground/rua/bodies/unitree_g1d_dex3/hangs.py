"""(HOST2_HANGS_FACT, read by skills/_hangs.py): how an upright thing hung in this hand's fingers after the hand's own lift, at the start of the next step of the lab.

run5 and run6 to 20:40, holds the policy had taken itself (what the helper had put into the hand is not counted: it stands straight), the thing's lean as the state told it.
nip touches with the last 5 mm of two finger ends, tip with the pads behind them."""

OFF_DEG = 3
# (from mm, to mm wide, from mm, to mm tall): (what these things were, {shape: (off_deg or more off upright, of)}); classes with thirty holds and more in each shape
HUNG = {
    (10, 14, 26, 36): ("2 mL vials", {"nip": (66, 66), "tip": (170, 239)}),
    (15, 19, 90, 125): ("15 mL tubes", {"nip": (79, 105), "tip": (61, 117)}),
    (21, 25, 60, 90): ("vials 23 mm wide", {"nip": (42, 50), "tip": (56, 121)}),
    (26, 32, 90, 125): ("50 mL tubes", {"nip": (17, 32), "tip": (13, 43)}),
}


def of(wide_mm: float, tall_mm: float) -> tuple | None:
    return next((v for (a, b, c, d), v in HUNG.items() if a - 0.5 <= wide_mm < b + 0.5 and c <= tall_mm <= d), None)
