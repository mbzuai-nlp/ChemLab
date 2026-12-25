"""what the text of a pour says more.  HOST2_POUR_FACTS=1 (default 0 = the texts as before) and HOST2_POUR_ROOM=1 (default 0).  Facts only: no judge, no reward, no way named.

HOST2_POUR_FACTS.  What was missing in 155 pours (run2 from round 30, run3, the exams; 14 judged OK):
  - tilts were told in whole degrees.  A full 1 L bottle gives 33 mL a degree: "start to leave at 74 deg, what is missing of the 10 mL has left at 75 deg", while 9.4 to 10.6 mL have left from
    74.57 to 74.60 deg.  Told now as finely as the accepted amount asks for, with the two ends of what is accepted and how much leaves per degree there;
  - "pour all" said no tilt before the first move, and no pour said where its lip was: both stand in the start facts now;
  - which way the vessel leans and about which axis a turn leans it further was never said (of the model's turns with the lip near the mouth a third went about the vertical, which leans nothing);
    the lean of a pipette and the turn that rights it have been told since 12-22;
  - the hand's xyz with the lip over the middle of the mouth, as for a pipette's tip: the model sent the HAND over the mouth in 168 of 316 calls;
  - a receiver that leans or lies was measured as if it stood (run3 k338: "lip 1.1 mm sideways" of a bottle that lay 0.15 m away);
  - powder: "start to leave at 90 deg, all of it has left at 88 deg": the last tilt was reckoned with one drop (0.1 mL) left in it, more than there was; now with the 5 % the judge lets stay.
HOST2_POUR_ROOM.  How far this arm can lean the vessel about the lip's lowest point (the joints alone, the reckoning of turn() itself; rua/bodies/<body>/tilt_room.py): 19 of 48 pours that began
over the mouth met a turn that the arm stopped, 9 of the 13 vessels dropped by regrip=True were let go right after one.
HOST2_POUR_START=1 (default 0; with HOST2_POUR_FACTS=1).  The tilt at which it starts.  Told was the tilt at which 0.1 mL is OUT; in 18 of 69 pours of run3 the judge saw flow before it.
A nearly full narrow vessel begins much earlier: a 2 mL vial at 47.8 deg (0.1 mL out at 56.5), a quartz cuvette with 3 mL at 13.9 (28.6); all others within 0.2 deg.  Told now: the tilt up to which
nothing leaves, never rounded up, and where 0.1 mL is a degree or more later, that tilt as well.  And all tilts from the amounts as the judge holds them, not from its row (rounded to 0.1 mL: 0.05 mL
more in the cuvette is 7 deg).
HOST2_POUR_THERE=1 (default 0; with HOST2_POUR_FACTS=1 and HOST2_POUR_ROOM=1).  Beside the hand's place over the mouth stands how far the arm leans the vessel each way FROM there, before the
hand is there: there().

HOST2_POUR_FITS=1 (12-23 after an earlier check; default 0; with HOST2_POUR_FACTS=1).  Where the hand as it is turned does not fit over the mouth, the nearest turn about the upright at which it does: fits().

HOST2_POUR_SWING=1 (12-23 after an earlier check; default 0; with HOST2_POUR_FACTS=1).  A call in which the vessel swung in the fingers that hold it says so and by how much.  run4 slot 24, k 243: the palm met
the waste bottle, the hand turned 54 deg, the tube in the tips of the fingers went from 36 to 25 deg and leaned another way; told was only how it leaned after.
HOST2_POUR_AXIS=1 (12-23 after an earlier check; default 0; with HOST2_POUR_FACTS=1).  The same two vectors in another order, the axis first: "tilted 30 deg (a positive turn about [-1.00, 0.00, 0.00]
leans it further, toward [0.00, 1.00, 0.00])": in 3 of 17 pours of run4 the first turn() went about the direction it leans to (15 deg of turn, 3 deg of lean).  And a call says what it did to the lean:
"the lean of X went from 30 to 33 deg in this call"."""
from __future__ import annotations

import importlib
import math
import os

NEARLY_DEG = 15.0                      # HOST2_POUR_CLEAR under this a vessel's lean is how it happens to hang in the hand: the four ways are told
UPRIGHT_DEG, LEANS_DEG = 3.0, 5.0      # under 3 deg a vessel has no direction yet (as for a tool); from 5 deg on a receiver is told as leaning (its own line in the facts begins there)
TO_LEANS_DEG = 30.0                    # HOST2_POUR_TO_LEANS=1: up to here a receiver that leans still takes a pour, and the line says of it all it says of one that stands
NEAR_FOOT_MM = 3.0                     # .. while the count takes the opening straight above its foot (HOST2_POUR_TRUE_MOUTH=0): only where a lip within 3 mm of the real mouth's middle still falls into that
OVER_MIN_MM = 10.0                     # the hand's place over the mouth is told this high over the rim when the lip is lower now (as for a pipette)
NEAR, ROOM_MM = 0.75, 250.0            # beside the mouth's middle by less than this share of its opening's radius: no other place is told (what lands anywhere within the opening is in; 12-23: a reader told the middle went after
                                       # 5 to 8 mm in a 17 mm mouth 15 times and pushed the bottle 100 mm along); further from it than ROOM_MM: no room
LIMIT_NEAR_MM = 50.0                   # so near under the judge's height the [target] line says the height
SWING_DEG = 5.0                        # a vessel that swung by less against the palm in one call: not told
SWING_FINE = 0.1                       # ... of a set amount told in tenths of a degree or finer (HOST2_POUR_AS_TURN): the litre bottle rolled 1.25 deg in the palm in a turn of 1.5 (0.06 deg are 2 mL), no line said so
MOVED_MM = 5.0                         # a receiver that moved by more in one call, or since the step began, is told
LEANS, LEANS_LEFT_DEG, LEANS_ASKED = (30.0, 45.0, 60.0, 70.0), 8.0, 16     # HOST2_POUR_LEANED=1: the leans looked at; so far under the first drop; so often move()'s own check is asked
LEANS_UP_MM = (50.0, 100.0, 150.0)     # ... and the heights over the rim, between the lowest at which the vessel passes the receiver and 10 mm under the lab's limit (13:44 by hand: at the balance only from 100 mm on)
RIM_NEAR_MM = 2.0                      # so near the opening's edge the lip's distance is told to 0.1 mm (HOST2_POUR_RIM)
ELSE_ASKED = 6                         # other turns about the upright whose arm is asked, at most (2 to 3 s each; HOST2_POUR_DEAD_END)
RIM_FREE_MM = 5.0                      # ... of the foot over the rim on the way there (HOST2_POUR_OVER_RIM)
HIGHER_MM = (0.0, 40.0, 80.0)          # over the lowest place told: where the hand does not fit there, these are looked at
BETTER_DEG = 5.0                       # another way of a lean is told where it leans the vessel at least so much further than the way it leans now
EDGE_SHARE = 0.35                      # a lip is wide, and told so, from this share of the receiver's opening on (HOST2_POUR_EDGE)
SIDES_MM = 20.0                                       # an edge narrower than this is told as before (HOST2_POUR_SIDES)
SIDE = "the edge's point on that side"
WAYS = (("forward", (1.0, 0.0)), ("to the right", (0.0, -1.0)), ("to the left", (0.0, 1.0)), ("back", (-1.0, 0.0)))


def on() -> bool:
    return os.environ.get("HOST2_POUR_FACTS", "0") == "1"


def first_line() -> bool:
    """RUA_FIRST_TEXT=1 or 2, told to the host too: the [target] line of turn 0 stands in the first message, so the start facts do not say its numbers a second time."""
    return (os.environ.get("RUA_FIRST_TEXT") or "0") != "0"


def start_on() -> bool:
    return os.environ.get("HOST2_POUR_START", "0") == "1"


def rest_on() -> bool:
    """(HOST2_POUR_REST=1, needs HOST2_POUR_START=1; default 0): what is still in the vessel is told for as long as the judge misses it.  The line stopped at 0.1 mL left (drop_ml), the judge counts
    unrounded: 1.898 of 2 mL, a tenth allowed, stood as "1.9 of 2 mL poured" with no word of a rest; the model: "its disappearance indicates the vial is empty", done(), WRONG_AMOUNT (run6, ester v98;
    4 of its 145 pours stood so at some turn)."""
    return start_on() and os.environ.get("HOST2_POUR_REST", "0") == "1"


def short_of(sess, r) -> tuple | None:
    """amounts() while the judge says that too little is in the receiver and what is still in the vessel would make it good; else None."""
    if not rest_on() or (r.get("own_code") or r.get("code") or "WRONG_AMOUNT") != "WRONG_AMOUNT":
        return None
    from matterix_tasks.chemlab_embodied import pour_check as PC
    try:
        a = amounts(PC, PC.profile(sess.inner.scene.assets[sess.ctx["pour_watch"].src]), sess, float(r.get("lies_deg") or 0.0))
    except Exception:  # noqa: BLE001 - not known: the line as it was
        return None
    if a is None:
        return None
    v0, into, left = a
    want, band = float(r.get("want_ml") or v0), float(r.get("band_ml") or 0.0)
    want = v0 if want >= 0.98 * v0 else want
    return a if into < want - band <= into + left else None


def axis_on() -> bool:
    return on() and os.environ.get("HOST2_POUR_AXIS", "0") == "1"


def swing_on() -> bool:
    return on() and os.environ.get("HOST2_POUR_SWING", "0") == "1"


def plus_on() -> bool:
    """(needs HOST2_POUR_FACTS=1): one way of saying how a vessel leans: every axis is named so that the turn about it is positive.  Upright it read "about [0, 1, 0] .., by a negative angle
    back", leaning "a positive turn about [0, -1, 0]": the policy took the new axis and kept its minus.  Next turns that went back: run5 59 of 188 after a negative one (37 of 303 after a positive one), rehearsal of next_h 37 of 50 (2 of 59)."""
    return on() and os.environ.get("HOST2_POUR_PLUS", "0") == "1"


def as_turn_on() -> bool:
    """(needs HOST2_POUR_FACTS=1): a set amount in the measure of turn(): the accepted tilts as so many degrees further than now, and how many mL a turn's swing past its end is.  Told were the
    accepted tilts themselves; the policy subtracted by head (litre bottle, at 73.26, "the accepted band is 74.16-74.22": asked 1.5 where 0.93 was told, then 1.0 for 0.68: 25.2 of 20 mL)."""
    return on() and os.environ.get("HOST2_POUR_AS_TURN", "0") == "1"


def pose_args_on() -> bool:
    """(run6, round 1; needs HOST2_POUR_FACTS=1): the hand's turn at a told place by the names move() takes it by: "yaw_deg -30, pitch_deg 15, roll_deg 0" where "ypr [-30, 15, 0]" stood.  The policy put
    the bare three into words, palm 'left-forward' for a palm that points down: the hand rolled by 90 deg on the way, half the tube beside the bottle (slot 39, k 117)."""
    return on() and os.environ.get("HOST2_POUR_POSE_ARGS", "0") == "1"


def ypr_words(d, y) -> str:
    return f"yaw_deg {y[0]}, pitch_deg {y[1]}, roll_deg {y[2]}" if d.get("pose_args") else f"ypr {y}"


def over_rim_on() -> bool:
    """(run6, round 2; needs HOST2_POUR_FACTS=1): the told place over the mouth is one at which the whole vessel, foot and all, is higher than the rim, where the lab's height and the arm allow it.  Told was the
    lowest at which it is clear once it is there: a leaning NMR tube with its foot beside the neck, 24 mm under the rim (slot 42, k 280): it met the bottle on the way and fell from the fingers.  Recorded (run5, run6, the
    rehearsals; the hand turned about the upright only): foot 10 mm or more under the rim at the end 3 of 8 NMR tubes lost on the way, else 0 of 15; all long tubes tipped by 10 deg or more 13 of 26 against 8 of 62."""
    return on() and os.environ.get("HOST2_POUR_OVER_RIM", "0") == "1"


def over_rim_mm(tilt_deg, shape, most_mm) -> float | None:
    """mm over the rim for the lip, in tens, at which the foot of a vessel leaning by tilt_deg is RIM_FREE_MM over it; None: higher than the lab takes a pour from."""
    t = math.radians(tilt_deg)
    x = 10.0 * math.ceil((1e3 * (shape[0] * math.cos(t) + shape[1] * math.sin(t)) + RIM_FREE_MM) / 10.0 - 1e-6)
    return x if x <= most_mm - 10.0 else None


def foot_mm(tilt_deg, at_mm, shape) -> dict:
    """{"foot_mm": N}: at a told place, the lip at_mm over the rim, the foot of the leaning vessel is N mm under the rim (from RIM_FREE_MM on); {}: it is not, or HOST2_POUR_OVER_RIM is off.  (16:58: where the arm or
    the lab's 200 mm leave only the low place, the text was silent about it.)"""
    t = math.radians(tilt_deg)
    x = 1e3 * (shape[0] * math.cos(t) + shape[1] * math.sin(t)) - at_mm
    return {"foot_mm": x} if over_rim_on() and x >= RIM_FREE_MM else {}


def foot_words(d) -> str:
    return f" (its foot is {d['foot_mm']:.0f} mm under that rim there)" if d.get("foot_mm") else ""


def dead_end_on() -> bool:
    """(run6, rounds 1 to 5; needs HOST2_POUR_FACTS=1, HOST2_POUR_ROOM=1): over the mouth, turned as told, the arm leans the vessel no way as far as the tilt at which it starts to leave: that is said of the place
    before the hand goes there, and at which other turn about the upright it does.  run5 and run6: 26 of 316 pours stood at such a place first (16 of them told by the text), 10 done; of the others 219 of 290."""
    return room_on() and on() and os.environ.get("HOST2_POUR_DEAD_END", "0") == "1"


def one_grip_on() -> bool:
    """(run6, round 7, slot 10, k 277; needs HOST2_POUR_FACTS=1): turn(.., regrip=True) of the hand that holds a pour's vessel is made as turn() without it: the hand is not opened there anyway (regrip.py falls),
    or it is, because the vessel touches the funnel, and lets it fall; and the arc of a grip is reckoned for a cap, not for this: run5 and run6: 5 of 9 such turns turned 0 deg, 0 of 686 plain ones; the line had told
    "to the left to 104 deg and more"."""
    return on() and os.environ.get("HOST2_POUR_ONE_GRIP", "0") == "1"


def one_grip(sess, a) -> dict:
    """The call as it is carried out: without regrip where the hand holds the open vessel that is poured from."""
    w = (getattr(sess, "ctx", None) or {}).get("pour_watch")
    if not one_grip_on() or w is None or a.get("control") != "turn" or not a.get("regrip"):
        return a
    from rua.skills.pour import closed as CL

    try:
        if sess.ad.gripped(sess.bs, a["hand"]) in (sess.ctx.get("container"), w.src) and not CL.closed(sess.inner, w.src):
            c = a.get("center")
            if c is None:                                   # the driver gives a plain turn its centre, the middle between the pads (step_session.py), a turn with regrip none; without one the body goes round the hand's own point
                c = [float(v) for v in sess.ad.observe(sess.bs)["hands"][a["hand"]]["grip_xyz"]]
            return dict(a, regrip=False, center=c)
    except Exception as exc:  # noqa: BLE001 - the call as it was asked
        sess.ctx["pour_one_grip_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return a


def rim_on() -> bool:
    """(run6, round 2; needs HOST2_POUR_FACTS=1): an opening of 13.5 mm radius was told as 14 mm, and the lip's distance came from points rounded to the millimetre: "13 mm sideways, over its opening of 14 mm
    radius" while all 31.1 mL went beside (slot 24, k 263).  run5 and run6: of 18 pours with the lip told between 0.9 of the radius and the radius, 3 went wholly and 3 partly beside."""
    return on() and os.environ.get("HOST2_POUR_RIM", "0") == "1"


def radius_words(mm, num) -> str:
    """13.5 -> '13.5', 17.0 -> '17' (HOST2_POUR_RIM), else as every length"""
    return f"{float(mm):.1f}".removesuffix(".0") if rim_on() else num(mm)


def rim_mm(lip, p_tgt, open_mm) -> float | None:
    """mm from the lip's lowest point to the receiver's upright line, unrounded, as the lab's count takes it (pour_check.evaluate: to the receiver's own place); None: not within RIM_NEAR_MM of the opening's edge."""
    x = 1e3 * math.dist([float(c) for c in lip[:2]], [float(c) for c in p_tgt[:2]])
    return x if abs(x - open_mm) <= RIM_NEAR_MM else None


def two_ends_on() -> bool:
    """(needs HOST2_POUR_FACTS=1): a heavy vessel that the thumb's end and one finger's alone hold is told with the line between the two ends (rua/bodies/<body>/two_ends.py)."""
    return on() and os.environ.get("HOST2_POUR_TWO_ENDS", "0") == "1"


def room_on() -> bool:
    return os.environ.get("HOST2_POUR_ROOM", "0") == "1"


def there_on() -> bool:
    return room_on() and on() and os.environ.get("HOST2_POUR_THERE", "0") == "1"


def lip_on() -> bool:
    """a pour's turn() ends ONCE where what the vessel holds comes to stand at its lip, in every pour alike, and says as a measured fact where the lip is then; the next turn goes on.
    run4 and run5: in 70 of the 72 calls in which a held vessel first ran beside, nothing was beside before that call and it stood under its first drop: all of it was lost inside one call."""
    return os.environ.get("HOST2_POUR_LIP", "0") == "1"


def edge_on() -> bool:
    """(needs HOST2_POUR_FACTS=1): a wide lip is told with its own middle and how far its edge is from there.  Upright, the "lowest point" is wherever the vessel happens to hang to; leaned another way,
    the edge on THAT side is the lowest.  run4 and run5: the lip's lowest point 0 mm beside the middle of the mouth, one turn about it, 13 to 19 mm beside at its end (50 mL tubes, lip 14 mm, opening
    14 mm): 4 pours; pours out of wide lips into an opening no wider (50 mL tubes, the acid, the 100 mL bottles): run4, begun far, 4 of 34 done."""
    return on() and os.environ.get("HOST2_POUR_EDGE", "0") == "1"


def sides_on() -> bool:
    """(needs HOST2_POUR_EDGE=1 and HOST2_POUR_ROOM=1): a flat dish whose edge is as wide as the opening under it (the XRD holder, 28 mm over a jar of 27.5): while it stands nearly upright the
    edge's point on each side the arm leans it to is named, with the way from there to the middle of the mouth.  room() has always reckoned each side about ITS point of the edge, and the words called all four
    "the lip's lowest point", the name of another point: run6 rounds 22 to 25, k 358: 3 of the 3 lost pours that can be read turned about that other point (or the dish's middle), 77 to 85 deg in one
    turn, and the lip was 26 to 49 mm beside the middle at its end."""
    return edge_on() and room_on() and os.environ.get("HOST2_POUR_SIDES", "0") == "1"


def sides(mid, edge_mm, mouth, rows) -> list:
    """[[way in words, the edge's point on that side, from there to the middle of the receiver's mouth]]: the ways the arm leans it far enough, or all four where none does."""
    far = {q[0] for q in rows or [] if q[2]}
    at = [(name, [mid[0] + 1e-3 * edge_mm * h[0], mid[1] + 1e-3 * edge_mm * h[1], mid[2]]) for name, h in WAYS if not far or name in far]
    return [[name, [float(c) for c in p], [round(float(m) - float(c), 3) for c, m in zip(p, mouth)]] for name, p in at]


def fits_on() -> bool:
    return on() and os.environ.get("HOST2_POUR_FITS", "0") == "1"


def ways_on() -> bool:
    return room_on() and os.environ.get("HOST2_POUR_WAYS", "0") == "1"


def clear_on() -> bool:
    """(needs HOST2_POUR_ROOM=1): how far the arm leans it WITH what stands there counted (rua/bodies/<body>/tilt_clear.py), and a vessel that is nearly upright is told by the four ways: which way
    it happens to hang is not told as the way to pour.  run4, lab 1, pours into the waste bottle beside the vacuum pump: first turn away from the pump 7 of 10 done, toward it 2 of 15, and "to 95 deg and
    more (the joints alone)" was told for both; of 72 first turns 64 took just the axis the line named."""
    return room_on() and os.environ.get("HOST2_POUR_CLEAR", "0") == "1"


# ---------------------------------------------------------------- the tilts
def decimals(lo, hi) -> int:
    """So many that the ends of what is accepted are at least three steps apart (at most 3)."""
    return min(3, max(0, math.ceil(-math.log10(max(1e-6, hi - lo) / 3.0))))


def inward(lo, hi, n) -> tuple:
    k = 10.0 ** n
    return math.ceil(lo * k - 1e-6) / k, math.floor(hi * k + 1e-6) / k


def tilts(PC, pr, left_ml, missing_ml=None, band_ml=0.0, small_keep=None, lies=0.0) -> dict:
    """Of left_ml still in the vessel: {runs_deg: from there on more leaves; done_deg: missing_ml more (None: all of it) has left; lo_deg, hi_deg: missing_ml -+ band_ml has; per_deg: mL a degree
    there; n: decimals that tell them apart}.  small_keep: mL that may stay of a fill under two drops (the judge's share)."""
    deg = lambda out: max(lies, math.degrees(PC.tilt_for(pr, left_ml * 1e-6, out)[0]))      # noqa: E731
    d = {"left_ml": left_ml, "part": missing_ml is not None, "runs_deg": deg(min(1e-7, 0.1e-6 * left_ml)), "n": 0}
    if start_on():
        d["first_deg"] = deg(1e-12 * left_ml)              # (a millionth of it is out)
    if missing_ml is None:
        d["done_deg"] = max(d["runs_deg"], deg(None if small_keep is None else max(0.0, left_ml - small_keep) * 1e-6))
        return d
    a, b = max(1e-3, missing_ml - band_ml), min(left_ml, missing_ml + band_ml)
    d.update(done_deg=deg(missing_ml * 1e-6), lo_deg=deg(a * 1e-6), hi_deg=deg(b * 1e-6))
    d["n"] = decimals(d["lo_deg"], d["hi_deg"])
    d["per_deg"] = (b - a) / max(1e-6, d["hi_deg"] - d["lo_deg"])
    return d


def of(sess, r) -> dict | None:
    """tilts() of the pour as it stands (r: the judge's own readout); part False and done_deg None: the asked amount is in."""
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from .judge import SMALL_ML, SMALL_SHARE

    v0 = float(r.get("fill_ml") or 0.0)
    left = float(r["left_in_source_ml"]) if r.get("left_in_source_ml") is not None else v0
    pr = PC.profile(sess.inner.scene.assets[sess.ctx["pour_watch"].src])
    if pr is None or left <= float(r.get("drop_ml") or PC.DROP_ML) and short_of(sess, r) is None:
        return None
    want, into, band = float(r.get("want_ml") or v0), float(r.get("into_opening_ml") or 0.0), float(r.get("band_ml") or 0.0)
    lies, whole = float(r.get("lies_deg") or 0.0), want >= 0.98 * v0
    exact = amounts(PC, pr, sess, lies) if start_on() else None
    if exact:
        v0, into, left = exact
    if whole:
        t = tilts(PC, pr, left, None, small_keep=SMALL_SHARE * v0 if v0 < SMALL_ML else None, lies=lies)
        return dict(t, beside_deg=float(r["beside_deg"])) if r.get("beside_deg") else t          # (HOST2_HOLDER_LIES)
    if into - (0.0 if exact else 0.05) - 1e-9 >= want - band:               # (r is rounded to 0.1 mL, the judge is not: 12-23, 18.8 of 20 mL, accepted from 18.8: judged too little, and no line said that more was missing)
        return dict(tilts(PC, pr, left, None, lies=lies), done_deg=None, n=tilts(PC, pr, left, 1.5 * band, band)["n"] if 0.0 < 2.5 * band < left else 0)      # (as finely as before: what more leaves is too much)
    if want - into >= 0.98 * left:                      # what went beside is missing now
        return tilts(PC, pr, left, None, lies=lies)
    return tilts(PC, pr, left, want - into, band, lies=lies)


def amounts(PC, pr, sess, lies) -> tuple | None:
    """(what it held, what is in the receiver, what is still in it), mL, as the judge holds them (its own track, its own count; the readout rounds them).  None: not known."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from .judge import leaves, split

    w, sc = sess.ctx["pour_watch"], sess.inner.scene
    v0, op, track = (sess.ctx.get("fill0") or (None,))[0], PC.opening(sc.assets[w.tgt]), getattr(w, "track", None)
    if v0 is None or op is None or track is None:
        return None
    off = [float(X.asset_spec(sc.assets[n]).get("base_offset_m", 0.0)) for n in (w.src, w.tgt)]
    into, _beside, left = split(PC, pr, float(v0) * 1e-6, leaves(track, sess.ctx.get("container"), PC, pr, op, off[1], off[0]) if lies > 0.0 else track, op, off[1], off[0])
    return float(v0), into, left


def deg_words(x, n, up=False, down=False) -> str:
    """up: a tilt that has to be reached is never told smaller than it is; down: one up to which nothing leaves, never larger."""
    k = 10.0 ** n
    if down:
        return f"{math.floor(x * k + 1e-6) / k:.{n}f}"
    return f"{(math.ceil(x * k - 1e-6) / k if up else x):.{n}f}"


def tilt_words(d, asked, ml, now=None) -> str:
    """The clause of the tilts, for the [target] line.  now: the vessel's tilt: how much further each end is, beside it (12-23: of 62 pours of run2 / run3 that began leaned, the first turn was that
    difference in 18; 8 turned by the told tilt itself, the policy on the finished text too: 74.16 deg from 48.72, the whole litre)."""
    s = f"the {ml(d['left_ml'])} mL still in it start to leave at a tilt of {_start(d)} deg" + _later(d, ml(min(0.1, 0.1 * d["left_ml"])))
    if d.get("done_deg") is None:
        return s
    if not d["part"]:
        return s + f", all of it has left at {deg_words(d['done_deg'], 0, True)} deg{further(float(deg_words(d['done_deg'], 0, True)), now, 0)}" + beside_words(d)
    return s + f", what is missing of the {ml(asked)} mL has left at {_part(d, now)}" + swing_words(d.get("swing"))


def beside_words(d) -> str:
    """HOST2_HOLDER_LIES: the powder pressed into a holder: the two tilts above are those over the opening."""
    return f" (with its lip over the opening; beside it, all from {d['beside_deg']:.0f} deg)" if d.get("beside_deg") else ""


def further(x, now, n) -> str:
    return "" if now is None or x - now < 0.5 * 10.0 ** -n else f", {x - now:.{n}f} deg further than now"


def _start(d) -> str:
    return deg_words(d["runs_deg"], d["n"]) if d.get("first_deg") is None else deg_words(d["first_deg"], d["n"], down=True)


def _later(d, amount) -> str:
    """Where the first of it leaves a degree or more before 0.1 mL (of a small fill a tenth) is out: that tilt as well."""
    return f" ({amount} mL has left at {deg_words(d['runs_deg'], d['n'])} deg)" if d.get("first_deg") is not None and d["runs_deg"] - d["first_deg"] >= 1.0 else ""


def _part(d, now=None) -> str:
    n = d["n"]
    lo, hi = inward(d["lo_deg"], d["hi_deg"], n)
    f = further(float(deg_words(d["done_deg"], n)), None if now is None else round(now, n), n)
    if d.get("as_turn") and now is not None and d["per_deg"] >= 1.0 and hi > round(now, n):      # (both ends measured from the tilt as it is told)
        return f"{deg_words(d['done_deg'], n)} deg{f} (accepted: from {max(0.0, lo - round(now, n)):.{n}f} to {hi - round(now, n):.{n}f} deg further than now; there {d['per_deg']:.0f} mL leave per degree)"
    return f"{deg_words(d['done_deg'], n)} deg{f} (accepted: from {lo:.{n}f} to {hi:.{n}f} deg; there {d['per_deg']:.0f} mL leave per degree)" if d["per_deg"] >= 1.0 else f"{deg_words(d['done_deg'], n)} deg{f}"


def swing(sess, t) -> list | None:
    """[(deg/s, deg)]: how far this body's turn swings past its end before it stands (measured, tilt_room.SWING), where that is more than the accepted range leaves room for."""
    if not t or not t.get("part") or t.get("hi_deg") is None:
        return None
    try:
        rows = getattr(importlib.import_module(type(sess.bs).__module__.rsplit(".", 1)[0] + ".tilt_room"), "SWING_AGAIN" if swing_on() and os.environ.get("HOST2_TURN_SMALL", "0") != "1" else "SWING_TRUE" if os.environ.get("HOST2_POUR_SWING_TRUE", "0") == "1" else "SWING", None)      # (HOST2_TURN_SMALL: the cause of the second table is gone)
    except ImportError:
        return None
    return [list(x) for x in rows] if rows and max(x[1] for x in rows) > 0.5 * (t["hi_deg"] - t["lo_deg"]) else None


def swing_words(rows) -> str:
    return "" if not rows else "; before it stands a turn of the hand swings past its end by " + ", ".join(f"up to {q[1]:.2f} deg{f' ({q[2]:.1f} mL)' if len(q) > 2 else ''} at {q[0]:g} deg/s" for q in rows)


def first_words(d) -> str:
    """The sentence of the start facts."""
    s = f" With this fill and shape the first of it leaves at a tilt of {_start(d)} deg" + _later(d, "0.1") + "; "
    return s + (f"the asked amount has left at {_part(d)}." if d["part"] else f"all of it has left at {deg_words(d['done_deg'], 0, True)} deg{beside_words(d)}.")


# ---------------------------------------------------------------- the lean and the place
def v3(v, n=2) -> str:
    return "[" + ", ".join(f"{float(c) + 0.0:.{n}f}".replace("-0.00", "0.00") for c in v) + "]"


def leaning(axis) -> dict:
    """axis: the vessel's own (foot to mouth), in the action frame -> {deg, toward, about}: a turn about `about` by a positive angle leans it further toward `toward`."""
    n = math.sqrt(sum(float(c) ** 2 for c in axis)) or 1.0
    x, y, z = (float(c) / n for c in axis)
    h = math.hypot(x, y)
    deg = math.degrees(math.atan2(h, z))
    return {"deg": deg, "toward": None, "about": None} if deg < UPRIGHT_DEG or h < 1e-6 else {"deg": deg, "toward": [x / h, y / h, 0.0], "about": [-y / h, x / h, 0.0]}


def lean_words(k, turned) -> str:
    """turned: the vessel's tilt as it is told."""
    if k.get("four") and k.get("plus"):
        return f"tilted {turned} deg ({'nearly ' if k['four'] == 'near' else ''}upright: a positive turn about [0, 1, 0] leans its mouth forward, about [0, -1, 0] back, about [1, 0, 0] to the right, about [-1, 0, 0] to the left)"
    if k.get("four"):
        return f"tilted {turned} deg ({'nearly ' if k['four'] == 'near' else ''}upright: a turn about [0, 1, 0] leans its mouth forward, by a negative angle back; about [1, 0, 0] to the right, by a negative angle to the left)"
    if not k.get("about"):
        return f"tilted {turned} deg (upright: a positive turn about [0, 1, 0] leans its mouth forward, about [1, 0, 0] to the right)"
    if axis_on():
        return f"tilted {turned} deg (a positive turn about {v3(k['about'])} leans it further, toward {v3(k['toward'])})"
    return f"tilted {turned} deg toward {v3(k['toward'])} (a positive turn about {v3(k['about'])} leans it further that way)"


NECK_M, GAP_M, NECK_GAP_M = 0.030, 0.004, 0.005      # as where a held pour begins (rua/host2/labtask/heldpour.py Held.clear): under its rim a vessel is its neck for 30 mm, then its body


def clears(tilt_deg, above_m, long_m, fat_m, wide_m, body_m) -> bool:
    """The held vessel (long, a cylinder of radius fat) leaning by tilt_deg, its lip's lowest point over the middle of the mouth and above_m over the rim, touches the receiver nowhere."""
    t = math.radians(tilt_deg)
    for i in range(25):
        s = long_m * i / 24.0
        z, x = above_m - s * math.cos(t) - fat_m * math.sin(t), s * math.sin(t) - fat_m / max(0.2, math.cos(t))
        if z < GAP_M and x < (body_m if z < -NECK_M else wide_m + NECK_GAP_M):
            return False
    return True


def place_mm(tilt_deg, up_mm, shape, most_mm) -> float | None:
    """mm over the rim, the lowest from where the lip is now up, at which the vessel turned as now passes the receiver with its lip over the middle; None: at none the lab allows (most_mm)."""
    lo = max(min(up_mm, most_mm - 10.0), OVER_MIN_MM)               # (higher than the lab takes a pour from: down again)
    for x in [lo] + [float(k) for k in range(int(lo // 10 + 1) * 10, int(most_mm) - 5, 10)]:
        if clears(tilt_deg, 1e-3 * x, *shape):
            return x
    return None


def within(base, axis, long_m, tgt, deep_m, body_m) -> float:
    """m of a vessel's axis (from its base up, long_m) that lie inside the receiver, under its rim.  12-23: a tube that had fallen into the waste bottle was told as "tilted 31 deg, 69 mm below the rim"."""
    n, k = 50, 0
    for i in range(n):
        v = [float(b) + float(a) * long_m * (i + 0.5) / n - float(c) for b, a, c in zip(base, axis, tgt["base"])]
        z = sum(x * float(u) for x, u in zip(v, tgt["axis"]))
        k += 0.0 < z < deep_m and math.dist(v, [z * float(u) for u in tgt["axis"]]) < body_m
    return long_m * k / n


def now(sess, r, hand) -> dict:
    """What the switches add to the [target] line's reading (rua/skills/_now.py _pour)."""
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.skills import _facts as F, _reward as RW

    w, inner = sess.ctx["pour_watch"], sess.inner
    sc = inner.scene
    p, q = inner.pose(w.src)
    lip, th = PC.lip_point(PC.profile(sc.assets[w.src]), p, q, RW.base_offset(inner, w.src))
    b, up = F.item(sess, sess.ctx["receiver"]), PC.qapply(q, (0.0, 0.0, 1.0))
    a, m = F.at(sess, lip), F.at(sess, [float(x) + float(y) * PC.opening(sc.assets[w.tgt])[0] for x, y in zip(b["base"], b["axis"])])
    o, t = F.at(sess, (0.0, 0.0, 0.0)), F.at(sess, [100.0 * float(c) for c in up])
    d = {"facts": on(), "tilt": math.degrees(th), "lean": leaning([(float(x) - float(y)) / 100.0 for x, y in zip(t, o)]), "lip": [float(c) for c in a], "mouth": [float(c) for c in m],
         "side_mm": 1e3 * math.dist([float(c) for c in a[:2]], [float(c) for c in m[:2]]), "up_mm": 1e3 * (float(a[2]) - float(m[2])), "to_leans": float(b["tilt"])}
    if clear_on() and d["lean"]["deg"] < NEARLY_DEG:
        d["lean"] = {"deg": d["lean"]["deg"], "toward": None, "about": None, "four": "near" if d["lean"].get("about") else "up", "axis": [(float(x) - float(y)) / 100.0 for x, y in zip(t, o)]}
    if plus_on():
        d["lean"]["plus"] = True                           # (the driver words it from here: no switch is asked there)
    if on():
        d["tilts"] = of(sess, r)
        if hand and (x := swing(sess, d["tilts"])):
            d["tilts"]["swing"] = [[v, g, g * d["tilts"]["per_deg"]] for v, g in x] if as_turn_on() and d["tilts"].get("per_deg") else x
        if as_turn_on() and d["tilts"]:
            d["tilts"]["as_turn"] = True                   # (the driver words it from here)
            sess.ctx["pour_part"] = bool(d["tilts"].get("part")) or bool(sess.ctx.get("pour_part"))
        sess.ctx["pour_n"] = max(int((d["tilts"] or {}).get("n") or 0), int(sess.ctx.get("pour_n") or 0))        # (as fine as the tilts are told: for leaned())
        p0, p1 = sess.ctx.setdefault("pour_receiver0", receiver(sess)), receiver(sess)                     # (first asked as the step starts)
        if p0 and p1 and 1e3 * math.dist(p0["p"], p1["p"]) >= MOVED_MM:
            d["to_moved_mm"] = 1e3 * math.dist(p0["p"], p1["p"])
        s, long_m, (deep, wide) = F.item(sess, sess.ctx["container"]), float(PC.profile(sc.assets[w.src])["z_lip"]), [float(c) for c in PC.opening(sc.assets[w.tgt])[:2]]
        x = within(s["base"], s["axis"], long_m, b, deep, max(float(b.get("r") or 0.0), wide))
        if x >= (0.5 if hand else 0.2) * long_m:                                                          # (a lip held a little way into the mouth is told as so many mm below the rim)
            d["in_mm"], d["long_mm"] = 1e3 * x, 1e3 * long_m
    if hand:
        g = [float(c) for c in F.model_xyz(sess, hand)]
        d["open_mm"] = 1e3 * float(PC.opening(sc.assets[w.tgt])[1])
        d["foot_off_mm"] = 1e3 * math.dist([float(c) for c in F.at(sess, b["base"])[:2]], [float(c) for c in m[:2]])
        if rim_on():
            d["rim"] = True                                # (the driver words it from here)
            from . import true_mouth as TM
            x = rim_mm(lip, TM.centre(*inner.pose(w.tgt), float(PC.opening(sc.assets[w.tgt])[0]) - RW.base_offset(inner, w.tgt))[0] if TM.on() else inner.pose(w.tgt)[0], d["open_mm"])
            if x is not None and d["to_leans"] < LEANS_DEG:
                d["rim_mm"] = x
        d["most_mm"] = float(PC.LIP_MAX_MM) if d["up_mm"] > float(PC.LIP_MAX_MM) > 0.0 else None                         # (POURED_FROM_TOO_HIGH: 12-23 icp2 k194: 29.9 of 30 mL from 279 mm over the rim)
        if ways_on() and stands(d) and 0.0 < float(PC.LIP_MAX_MM) - LIMIT_NEAR_MM < d["up_mm"] <= float(PC.LIP_MAX_MM):
            d["limit_mm"] = float(PC.LIP_MAX_MM)       # (12-23 21:03: 186 mm as the pour began, 202 as it ran: 48.4 of 50 mL in, POURED_FROM_TOO_HIGH; told was the limit only from 200 mm on)
        if stands(d) and (d["side_mm"] > NEAR * d["open_mm"] or d["most_mm"]) and (d.get("tilts") or {}).get("done_deg") is not None:      # (while something is still to be poured)
            s = F.item(sess, sess.ctx["container"])
            pr, wide = PC.profile(sc.assets[w.src]), float(PC.opening(sc.assets[w.tgt])[1])
            shape = (float(s.get("h") or 0.0), max(float(s.get("r") or 0.0), float(pr["r_lip"])), wide, max(float(b.get("r") or 0.0), wide))
            d.update(over(sess, hand, d, g, shape, float(PC.LIP_MAX_MM), sess.ctx["container"], float(pr["r_lip"])))
        if edge_on() and (d.get("tilts") or {}).get("done_deg") is not None:                          # (while something is still to be poured)
            r_lip = 1e3 * float(PC.profile(sc.assets[w.src])["r_lip"])
            if r_lip >= EDGE_SHARE * d["open_mm"]:
                d["own_mouth"], d["edge_mm"] = own_mouth(sess), r_lip
        if room_on() and stands(d) and d["side_mm"] <= ROOM_MM and d["up_mm"] > -ROOM_MM:
            d["room"] = room(sess, hand, d, float(PC.profile(sc.assets[w.src])["r_lip"]), r)
        if sides_on() and d.get("room") and d.get("own_mouth") and not d["lean"].get("about") and d["edge_mm"] >= max(SIDES_MM, d["open_mm"]):
            d["sides"] = sides(d["own_mouth"], d["edge_mm"], d["mouth"], d["room"])
        if pose_args_on():
            d["pose_args"] = True                          # (the driver words it from here)
        if two_ends_on() and (d.get("tilts") or {}).get("done_deg") is not None and (x := two_ends(sess, hand, d["lean"])):      # (while something is still to be poured)
            d["ends"] = x
        if there_on() and not d.get("room") and (d.get("hand_at") or d.get("fits")) and not d["most_mm"]:
            x = there(sess, hand, d, g, float(PC.profile(sc.assets[w.src])["r_lip"]), r)
            if x:
                d["there"] = x
        if dead_end_on() and stands(d) and not d["most_mm"] and (d.get("tilts") or {}).get("done_deg") is not None:      # (while something is still to be poured)
            r_lip, told = float(PC.profile(sc.assets[w.src])["r_lip"]), bool(d.get("hand_at") or d.get("fits"))
            rows = (d.get("there") or there(sess, hand, d, g, r_lip, r)) if told else d.get("room") if d["side_mm"] <= d["open_mm"] else None
            if dead(rows, d["tilts"]):
                x = elsewhere(sess, hand, d, g, r_lip, r, sess.ctx["container"])
                d.update({"dead": True} if x == "" else {"dead": True, "else": x}, **({"there": rows} if told else {}))
                if x is None:                          # (k 58 by hand: none told, and leaned 70 deg forward it goes over that mouth and pours)
                    s, pr = F.item(sess, sess.ctx["container"]), PC.profile(sc.assets[w.src])
                    wide = float(PC.opening(sc.assets[w.tgt])[1])
                    shape = (float(s.get("h") or 0.0), max(float(s.get("r") or 0.0), float(pr["r_lip"])), wide, max(float(b.get("r") or 0.0), wide))
                    d["else_leaned"] = else_leaned(sess, hand, g, d, shape, float(PC.LIP_MAX_MM), sess.ctx["container"], r_lip, r)
    return d


def dead(rows, t) -> bool:
    """No way of the arm's leans it as far as where what it holds starts to leave."""
    return bool(rows) and not any(q[2] for q in rows) and max(q[1] for q in rows) < float(t.get("runs_deg") or t["done_deg"])


def elsewhere(sess, hand, d, g, r_lip, r, name):
    """{"turn", "hand_at", "ypr", "rows"}: the nearest other turn of the hand about the upright through the lip over the mouth's middle from which the arm leans the vessel as far as is needed; where there is none such, the
    nearest from which it leans it at least to where it starts to leave; None: from none of those tried; "": not all of them were looked at, or the arm's ways from one are not known (nothing is told: 17:23).  As fits(), then room() with the joints move() would leave there.  Nothing moves."""
    import numpy as np

    from rua.host2 import hand_words as HW
    from rua.skills import _clear_turn as CT

    ad = getattr(sess, "ad", None)
    if getattr(ad, "stands_clear", None) is None or getattr(ad, "would_stand", None) is None:
        return ""
    q = (ad.observe(sess.bs)["hands"].get(hand) or {}).get("quat_xyzw")
    if q is None:
        return ""
    (ph, R), lip, here = sess.bs.hand_pose(hand), np.asarray(d["lip"], float), (d.get("fits") or {}).get("turn") or 0
    up = float(d["at_mm"]) if d.get("at_mm") is not None and (d.get("hand_at") or d.get("fits")) else float(d["up_mm"])
    goal = np.asarray([d["mouth"][0], d["mouth"][1], d["mouth"][2] + 1e-3 * up], float)
    seen, key = sess.ctx.setdefault("pour_else", {}), (hand, here, round(d["tilt"]), *(round(float(c), 2) for c in goal), *(round(float(c), 1) for row in R for c in row), d["tilts"].get("done_deg"))
    if key in seen:
        return seen[key]
    asked, out, some, blind = 0, None, None, False
    for t in [x for x in CT.TURNS_DEG + CT.FURTHER_DEG if x != here]:
        D = CT._rz(t)
        if not ad.stands_clear(sess.bs, hand, goal + D @ (np.asarray(ph, float) - lip), D @ np.asarray(R, float), (name,)):
            continue
        asked += 1
        if asked > ELSE_ASKED:
            blind = True
            break
        at = goal + D @ (np.asarray(g, float) - lip)
        rows = there_at(sess, hand, d, g, r_lip, r, at, t)
        if not rows:                                   # (the way there goes around something: how the arm would stand there is not known)
            blind = True
            continue
        if any(x[2] for x in rows) or (some is None and not dead(rows, d["tilts"])):
            k = {"turn": t, "hand_at": [round(float(c), 3) for c in at], "rows": rows,
                 "ypr": [round(float(c)) for c in HW.angles(HW.quat([[float(c) for c in row] for row in D @ np.asarray(HW.rot(q), float)]))]}
            if any(x[2] for x in rows):
                out = k
                break
            some = k
    seen[key] = out or some or ("" if blind else None)
    return seen[key]


ENDS_MNM = 10.0                        # from this torque about the line on (the vessel leaned 90 deg about it) it is told: recorded, 11 of 25 turns with 16 mN m and more swung in the fingers, 7 of 193 under 4
ENDS_SWUNG_DEG = 5.0                   # ... or once it has turned so far in the fingers in one call of this pour (run5, run6: the next turns of 15 deg or more went 20 deg into the fingers or lost it: 51 of 199 then, 26 of 987 before; 20 deg until 12-24 17:57)
ENDS_LEVEL = 0.5                       # a line steeper than this has no lean about it


def two_ends(sess, hand, lean) -> dict | None:
    """{"line", "g", "arm_mm", "mNm", "off": deg between the line and the axis about which it leans further now, or None}; None: not told."""
    try:
        at = importlib.import_module(type(sess.bs).__module__.rsplit(".", 1)[0] + ".two_ends")
    except ImportError:
        return None
    try:
        name = sess.ad.gripped(sess.bs, hand)
        d = at.hold(sess.bs, hand, name) if name else None
    except Exception as exc:  # noqa: BLE001 - a fact for a line, never the end of a reading
        sess.ctx["pour_ends_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return None
    if d is None or (d["mNm"] < ENDS_MNM and not sess.ctx.get("pour_swung")):
        return None                                    # (a light one is told of once it has swung in this pour: run6, slot 17, k 243, 15 mL tube: 71 of the hand's 85 deg, and the next turn lost it)
    if math.hypot(*d["line"][:2]) < ENDS_LEVEL:
        return None
    k = lean.get("about")
    return dict(d, off=math.degrees(math.acos(min(1.0, abs(sum(float(p) * float(q) for p, q in zip(k, d["line"])))))) if k else None)


def ends_words(e, num) -> str:
    """'; only the thumb's end and one finger's hold it, 56 g whose middle is 55 mm from them: about the line between the two ends, [0.94, -0.32, 0.11], nothing but their friction turns it with the hand (the turn that
    leans it further now goes 12 deg off that line)'.  (no second pair of axes beside the one that leans it further.)"""
    return f"; only the thumb's end and one finger's hold it, {num(e['g'])} g whose middle is {num(e['arm_mm'])} mm from them: about the line between the two ends, {v3(e['line'])}, nothing but their friction turns it with the hand" \
        + (f" (the turn that leans it further now goes {e['off']:.0f} deg off that line)" if e.get("off") is not None else "")


def over(sess, hand, d, g, shape, most_mm, name, r_lip=None) -> dict:
    """{"at_mm", "hand_at", "no"}: how far over the rim and where the hand is once the lip is over the middle, turned as now: the lowest of HIGHER_MM at which the hand stands clear of the room by the body's own look;
    where it does at none, only what is in the way ("no"): a place that no hand reaches is not told.  Nothing moves."""
    from rua.skills import _tool_words as TW

    low = place_mm(d["tilt"], d["up_mm"], shape, most_mm)
    if low is not None and d["to_leans"] >= LEANS_DEG:  # (the high side of a leaning mouth stands so much over its middle)
        low = min(most_mm - 10.0, low + 1e3 * shape[3] * math.sin(math.radians(d["to_leans"])))
    if low is None:
        return dict({"at_mm": None}, **ask_leaned(sess, hand, g, d, shape, most_mm, name, r_lip))
    at = lambda x: [round(g[0] + d["mouth"][0] - d["lip"][0], 3), round(g[1] + d["mouth"][1] - d["lip"][1], 3), round(g[2] + 1e-3 * (x - d["up_mm"]), 3)]      # noqa: E731
    ad = getattr(sess, "ad", None)
    if ad is None:                                     # (a session without a body: tests)
        return {"at_mm": low, "hand_at": at(low)}
    clear, (ph, R), H, why = getattr(ad, "stands_clear", None), sess.bs.hand_pose(hand), {"hand": hand, "g": g}, {}
    seen = sess.ctx.setdefault("pour_over", {})        # (turned as now it is the same place turn after turn: asked once)
    turn = tuple(round(float(c), 2) for r in R for c in r)
    rim = over_rim_mm(d["tilt"], shape, most_mm) if over_rim_on() and d["to_leans"] < LEANS_DEG else None
    rim = rim if rim is not None and rim > low and clears(d["tilt"], 1e-3 * rim, *shape) else None
    for x in ([rim] if rim else []) + [low + k for k in HIGHER_MM if not k or low + k <= most_mm - 10.0 and clears(d["tilt"], 1e-3 * (low + k), *shape)]:
        key = (hand, turn, tuple(round(c, 2) for c in at(x)))
        if key not in seen:                            # the quick look only rules out (0.3 s); what is told has passed move()'s own check (1.5 s)
            quick = clear is None or bool(clear(sess.bs, hand, [float(a) + b - c for a, b, c in zip(ph, at(x), g)], R, (name,)))
            seen[key] = TW.no_room(sess, H, name, at(x), None, sure=True) if quick or x == low else "-"
        if not seen[key]:
            return {"at_mm": x, "hand_at": at(x), **(foot_mm(d["tilt"], x, shape) if d["to_leans"] < LEANS_DEG else {})}
        why[x] = seen[key]
    out = {"at_mm": low, "no": why[low]}
    if fits_on() and clear is not None and getattr(ad, "would", None) is not None:
        for x in ([rim] if rim else []) + [low]:
            key = ("fits", hand, turn, tuple(round(c, 2) for c in at(x)))
            if key not in seen:
                seen[key] = fits(sess, hand, g, d, x, name)
            out["fits"] = seen[key]
            if out["fits"]:
                out["fits"] = dict(out["fits"], **(foot_mm(d["tilt"], x, shape) if d["to_leans"] < LEANS_DEG else {}))
                break
        if not out["fits"]:
            out.update(ask_leaned(sess, hand, g, d, shape, most_mm, name, r_lip))
    return out


def ask_leaned(sess, hand, g, d, shape, most_mm, name, r_lip) -> dict:
    """{"leaned": ...} once for a turn of the hand and a place of the mouth; {}: not asked."""
    ad = getattr(sess, "ad", None)
    if not leaned_on() or r_lip is None or getattr(ad, "stands_clear", None) is None or getattr(ad, "would", None) is None:
        return {}
    seen = sess.ctx.setdefault("pour_over", {})
    key = ("leaned", hand, tuple(round(float(c), 1) for r in sess.bs.hand_pose(hand)[1] for c in r), tuple(round(float(c), 2) for c in d["mouth"]))
    if key not in seen:
        seen[key] = lean_over(sess, hand, g, d, shape, most_mm, name, r_lip)
    k = seen[key]
    return {} if k == "" else {"leaned": dict(k, **(foot_mm(k["lean"], k["at_mm"], shape) if d["to_leans"] < LEANS_DEG else {})) if k else k}


def fits(sess, hand, g, d, low, name) -> dict | None:
    """{"turn", "hand_at", "ypr"}: the nearest turn of the hand about the upright line through the lip (the vessel keeps its lean) at which it fits with the lip low mm over the middle, by the body's own look, then by move()'s own
    check, as the places' turns are found (_clear_turn.py); None: at none of them.  Nothing moves.  Why (photoreactor k 93): the facts said the mouth is within that hand's reach, the line that the hand
    does not fit "turned as now", and none which turn does; run4's pours begun far: told 38 times, 4 done; not told 77, 18 done."""
    import numpy as np

    from rua.host2 import hand_words as HW
    from rua.skills import _clear_turn as CT

    q = (sess.ad.observe(sess.bs)["hands"].get(hand) or {}).get("quat_xyzw")
    if q is None:
        return None
    (ph, R), lip = sess.bs.hand_pose(hand), np.asarray(d["lip"], float)
    goal = np.asarray([d["mouth"][0], d["mouth"][1], d["mouth"][2] + 1e-3 * low], float)
    for t in CT.TURNS_DEG[1:] + CT.FURTHER_DEG:
        D = CT._rz(t)
        p, R1 = goal + D @ (np.asarray(ph, float) - lip), D @ np.asarray(R, float)
        if not sess.ad.stands_clear(sess.bs, hand, p, R1, (name,)):
            continue
        w = sess.ad.would(sess.bs, hand, p, R1)
        if w.get("free") or w.get("why") == "in_the_way":          # (as no_room: it fits there; whether a way leads there from here is move()'s matter)
            return {"turn": t, "hand_at": [round(float(c), 3) for c in goal + D @ (np.asarray(g, float) - lip)],
                    "ypr": [round(float(c)) for c in HW.angles(HW.quat([[float(c) for c in row] for row in D @ np.asarray(HW.rot(q), float)]))]}
    return None


def else_leaned(sess, hand, g, d, shape, most_mm, name, r_lip, r) -> dict | None:
    """HOST2_POUR_DEAD_END=1: over a mouth where every turn about the upright is a dead end, the leaned place (ask_leaned) with how far the arm leans the vessel on from there ("rows", None: not known); None: there is none, or it is
    a dead end too.  Nothing moves."""
    import numpy as np

    k = ask_leaned(sess, hand, g, d, shape, most_mm, name, r_lip).get("leaned")
    if not k:
        return None
    u = np.asarray(k["D"], float) @ np.asarray(own_axis(sess), float)
    rows = there_at(sess, hand, dict(d, tilt=k["lean"], lean=leaning([float(c) for c in u])), g, r_lip, r, k["hand_at"], 0, k["D"])
    return None if dead(rows, d["tilts"]) else dict(k, rows=rows)


def leaned_on() -> bool:
    """where hand or vessel fit over the mouth at no turn about the upright, the lean at which they do.  run5 rounds 1 to 18: the acid bottle into the tubes at the balance 0 of 10, the long autosorb tubes 2 of 12:
    "nor at any turn about the upright", "its own body would be in waste_solid_powder", and not a word that leaned they pass; by hand both went over it leaned."""
    return fits_on() and os.environ.get("HOST2_POUR_LEANED", "0") == "1"


def lean_over(sess, hand, g, d, shape, most_mm, name, r_lip):
    """{"lean", "way", "hand_at", "ypr", "at_mm"}: the least of LEANS at which hand and vessel fit with the lip over the middle, to one of the four sides (a vessel that leans already: the way it leans), before anything leaves it;
    by the vessel's own shape, the body's own look, then move()'s own check.  None: at none;
    "": not all of them were looked at (nothing is told).  Nothing moves."""
    import numpy as np

    from rua.host2 import hand_words as HW

    q, t, k = (sess.ad.observe(sess.bs)["hands"].get(hand) or {}).get("quat_xyzw"), d.get("tilts") or {}, d["lean"]
    if q is None or t.get("runs_deg") is None:
        return ""
    (ph, R), M = sess.bs.hand_pose(hand), np.asarray(own_mouth(sess), float)
    ph, R, g = np.asarray(ph, float), np.asarray(R, float), np.asarray(g, float)
    a, top = np.asarray(own_axis(sess), float), min(float(t.get("first_deg") or 1e9), float(t["runs_deg"])) - LEANS_LEFT_DEG
    ways = WAYS if k["deg"] < NEARLY_DEG else (("the way it leans", tuple(float(c) for c in k["toward"][:2])),)
    asked, todo = 0, [x for x in LEANS if d["tilt"] + 5.0 < x <= top]
    for L in todo:
        low = place_mm(L, OVER_MIN_MM, shape, most_mm)
        if low is None:
            continue
        c, s_ = math.cos(math.radians(L)), math.sin(math.radians(L))
        for way, h in ways:
            n = math.hypot(*h) or 1.0
            h = (h[0] / n, h[1] / n)
            best, D = None, _onto(a, np.array([h[0] * s_, h[1] * s_, c]))
            P = M + r_lip * np.array([h[0] * c, h[1] * c, -s_])                      # (its lip's lowest point, leaned so about its mouth's middle)
            pose = lambda x: (M + D @ (ph - M) + (go := np.array([d["mouth"][0], d["mouth"][1], d["mouth"][2] + 1e-3 * x]) - P), D @ R, M + D @ (g - M) + go)      # noqa: B023,E731
            up = [x for x in [low] + [y for y in LEANS_UP_MM if y > low + 10.0] + [most_mm - 10.0] if low <= x <= most_mm - 10.0 and sess.ad.stands_clear(sess.bs, hand, *pose(x)[:2], (name,))]
            for x in up[-1:] + up[:-1]:                    # the highest first: what is in the way stands below; then the lowest that passes
                asked += 1
                if asked > LEANS_ASKED:
                    return ""
                w = sess.ad.would(sess.bs, hand, *pose(x)[:2])
                if w.get("free") or w.get("why") == "in_the_way":
                    best = x
                    if x < up[-1] or len(up) == 1:
                        break
                elif x == up[-1]:
                    break
            if best is not None:
                return {"lean": L, "way": way, "at_mm": best, "hand_at": [round(float(v), 3) for v in pose(best)[2]], "D": [[float(v) for v in row] for row in D],
                        "ypr": [round(float(v)) for v in HW.angles(HW.quat([[float(v) for v in row] for row in D @ np.asarray(HW.rot(q), float)]))]}
    return None if todo and todo[-1] == LEANS[-1] else ""


def _onto(a, b):
    """The least rotation that brings the direction a onto b."""
    import numpy as np

    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c) if c > -0.999 else np.diag([1.0, -1.0, -1.0])


def own_axis(sess) -> list:
    """The held vessel's own axis, foot to mouth, action frame."""
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.skills import _facts as F

    o, t = F.at(sess, (0.0, 0.0, 0.0)), F.at(sess, [100.0 * float(c) for c in PC.qapply(sess.inner.pose(sess.ctx["pour_watch"].src)[1], (0.0, 0.0, 1.0))])
    return [(float(x) - float(y)) / 100.0 for x, y in zip(t, o)]


def receiver(sess) -> dict | None:
    """Where the receiver of a pour stands now (world), for moved(); None: no pour, or the switch is off."""
    w = (getattr(sess, "ctx", None) or {}).get("pour_watch")
    if not on() or w is None:
        return None
    from matterix_tasks.chemlab_embodied import pour_check as PC

    try:
        p, q = sess.inner.pose(w.tgt)
    except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
        return None
    return {"name": sess.ctx["receiver"], "p": [float(c) for c in p], "tilt": math.degrees(math.acos(max(-1.0, min(1.0, float(PC.qapply(q, (0.0, 0.0, 1.0))[2])))))}


def in_palm(sess) -> dict | None:
    """{hand, axis}: the hand that holds the pour's vessel and the vessel's own long axis as that palm sees it; None: in no hand, or not to be read (a fact for a line, never the end of a motion)."""
    import numpy as np
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.skills import _facts as F

    try:
        src = sess.ctx["pour_watch"].src
        h = F.holder(sess, src)
        if h is None:
            return None
        p, q = sess.inner.pose(src)
        p, o = np.asarray(p, float), np.asarray(sess._o0(), float)
        to = lambda x: np.asarray(sess.ad.to_action(sess.bs, o + x), float)      # noqa: E731 - (not _facts.at: outside a reading its frame is not the body's; as _tool_words.in_hand)
        v = to(p + np.asarray(PC.qapply(q, (0.0, 0.0, 1.0)), float)) - to(p)
        return {"hand": h, "axis": np.asarray(sess.bs.hand_pose(h)[1], float).T @ (v / np.linalg.norm(v))}
    except Exception:  # noqa: BLE001
        return None


def swung(a, b, least=SWING_DEG) -> dict | None:
    """{hand, swing_deg} between two readings of in_palm; None: under least, or not in the same hand before and after.  Pure."""
    if not a or not b or a["hand"] != b["hand"]:
        return None
    deg = math.degrees(math.acos(max(-1.0, min(1.0, float(sum(float(x) * float(y) for x, y in zip(a["axis"], b["axis"])))))))
    return {"hand": a["hand"], "swing_deg": round(deg, 1 if least >= SWING_DEG else 2)} if deg >= least else None


def lean_start(sess) -> float | None:
    """A call begins: how far the pour's vessel leans now; the watch's furthest tilt starts anew."""
    w = (getattr(sess, "ctx", None) or {}).get("pour_watch")
    if not on() or w is None or not hasattr(w, "peak"):
        return None
    try:
        w.peak = None
        sess.ctx.pop("pour_palm0", None)
        if swing_on():
            sess.ctx["pour_palm0"] = in_palm(sess)
        return float(sess.inner.tilt_deg(sess.inner.pose(w.src)[1]))
    except Exception:  # noqa: BLE001 - as receiver()
        return None



LIP_DEG = 0.3                          # the turn ends so far under the tilt at which the first of it leaves (a stopped turn goes 0.06 to 0.2 deg past its end: tilt_room.SWING)


def lip_watch(sess, a):
    """For one turn() of the hand that holds a pour's open vessel, begun under the tilt at which the first of it leaves: f(lag) -> does it stand at the lip now?  lag: deg the hand is behind what it was sent to.
    None: no such turn, or the pour had its one stop.  Costs one reading of the vessel's tilt a step of the turn."""
    ctx = getattr(sess, "ctx", None) or {}
    w = ctx.get("pour_watch")
    if not lip_on() or w is None or ctx.get("pour_lip") or a.get("control") != "turn":
        return None
    from rua.skills.pour import closed as CL

    try:
        if sess.ad.gripped(sess.bs, a["hand"]) not in (ctx.get("container"), w.src) or CL.closed(sess.inner, w.src):
            return None
        t = of(sess, w.readout(ctx))
        lean = lambda: float(sess.inner.tilt_deg(sess.inner.pose(w.src)[1]))      # noqa: E731
        if not t or t.get("done_deg") is None or lean() >= float(t["runs_deg"]) - LIP_DEG:
            return None
    except Exception as exc:  # noqa: BLE001 - a turn is not kept back by its watch
        ctx["pour_lip_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return None
    end = float(t["runs_deg"]) - LIP_DEG

    def stands(lag) -> bool:
        if lean() + float(lag) < end:
            return False
        ctx["pour_lip"] = True
        return True

    return stands


def at_lip(sess) -> str:
    """Where the lip is as the turn ended there: 'the liquid stands at the lip; the lip's lowest point is 23 mm beside the middle of qtube50_2's mouth (opening: 14 mm radius)'."""
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.skills import _now as NW, _reward as RW

    w, inner = sess.ctx["pour_watch"], sess.inner      # (in the room's own frame: outside a reading _facts.at's is not the body's; both stand upright, so what is level is the same)
    sc, (p, q), (pt, qt) = inner.scene, inner.pose(w.src), inner.pose(w.tgt)
    lip, _t = PC.lip_point(PC.profile(sc.assets[w.src]), p, q, RW.base_offset(inner, w.src))
    op, up = PC.opening(sc.assets[w.tgt]), PC.qapply(qt, (0.0, 0.0, 1.0))
    m = [float(x) + (float(op[0]) - RW.base_offset(inner, w.tgt)) * float(y) for x, y in zip(pt, up)]
    what = "solid" if (sess.ctx.get("plan") or {}).get("solid") else "liquid"
    side = 1e3 * math.dist([float(c) for c in lip[:2]], m[:2])
    near = rim_on() and abs(side - 1e3 * float(op[1])) <= RIM_NEAR_MM
    return f"the {what} stands at the lip; the lip's lowest point is {format(side, '.1f') if near else NW.num(side)} mm beside the middle of {sess.ctx['receiver']}'s mouth (opening: {radius_words(1e3 * float(op[1]), NW.num)} mm radius)"


def leaned(sess, start) -> dict | None:
    """Of the call that ends: the furthest the vessel leaned on the way, where that is further than it stood before and stands after.  12-23, the policy on a litre bottle: asked for 74.20 deg by the
    text's own number and turned back in the same turn(); the arm swung 0.20 deg past it (9 mL) and no line said so."""
    w = (getattr(sess, "ctx", None) or {}).get("pour_watch")
    if start is None:
        return None
    fine = as_turn_on() and bool(sess.ctx.get("pour_part")) and int(sess.ctx.get("pour_n") or 0) >= 1      # (a set amount of which a degree is 10 mL or more: what the vessel makes of the hand's turn is told in the measure of its tilts)
    sw = swung(sess.ctx.pop("pour_palm0", None), in_palm(sess), SWING_FINE if fine else SWING_DEG) if swing_on() else None
    if sw and two_ends_on() and sw["swing_deg"] >= ENDS_SWUNG_DEG:
        sess.ctx["pour_swung"] = True
    sw = {"name": sess.ctx["container"], **sw, **({"n": int(sess.ctx.get("pour_n") or 0), "fine": True} if fine else {})} if sw else None
    if getattr(w, "peak", None) is None:
        return sw
    lean = {"name": sess.ctx["container"], "from_deg": round(float(start), 3)} if axis_on() else {}
    end, n = float(sess.inner.tilt_deg(sess.inner.pose(w.src)[1])), int(sess.ctx.get("pour_n") or 0)
    if lean and abs(end - start) >= (10.0 ** -n if fine else max(1.0, 10.0 ** -n)):
        sw = {**lean, "end_deg": round(end, 3), "n": n, **(sw or {})}
    if fine:
        sw = {**(sw or {"name": sess.ctx["container"], "end_deg": round(end, 3), "n": n}), "fine": True}
    return {"name": sess.ctx["container"], "most_deg": round(float(w.peak), 3), "end_deg": round(end, 3), "n": n, **(sw or {})} if w.peak - max(start, end) >= max(0.02, 0.5 * 10.0 ** -n) else sw


def leaned_words(d) -> str:
    s = f"; on the way {d['name']} leaned to {d['most_deg']:.{int(d['n'])}f} deg, at its end {d['end_deg']:.{int(d['n'])}f} deg" if isinstance(d, dict) and d.get("most_deg") is not None else ""
    if isinstance(d, dict) and d.get("from_deg") is not None:
        s = (f"; the lean of {d['name']} went from {d['from_deg']:.{int(d['n'])}f} to {d['end_deg']:.{int(d['n'])}f} deg in this call"
             + (f", to {d['most_deg']:.{int(d['n'])}f} deg on the way" if d.get("most_deg") is not None and f"{d['most_deg']:.{int(d['n'])}f}" != f"{d['end_deg']:.{int(d['n'])}f}" else ""))
    if isinstance(d, dict) and d.get("one_grip"):
        s = f"; {d['name']} is being poured from and was not let go: turned in one grip, as without regrip" + s
    if isinstance(d, dict) and d.get("swing_deg") is not None:
        s += f"; in this call {d['name']} turned {d['swing_deg']:.{int(d['n']) if d.get('fine') else 0}f} deg in the {d['hand']} hand's fingers"
    return s


def moved(sess, was) -> dict | None:
    """What one call did to the receiver, as session.py's own "item" of a thing no hand holds (step_session._item_moved words it: "in this call X was moved 12 mm" / "fell over").  12-23: a waste
    bottle was pushed 100 mm along in 15 moves and no line said so."""
    now_ = receiver(sess) if was else None
    if now_ is None or now_["name"] != was["name"]:
        return None
    mm = 1e3 * math.dist(now_["p"], was["p"])
    return {"name": was["name"], "moved_mm": round(mm, 1), "tilt_deg": round(now_["tilt"], 1), "tilt0_deg": round(was["tilt"], 1), "held": False} if mm >= MOVED_MM or now_["tilt"] - was["tilt"] > 20.0 else None


def there(sess, hand, d, g, r_lip, r) -> list | None:
    """room() for the place over the mouth that the line names, before the hand is there: with the joints move() would come to stand in (bodies.py would_stand).  None: the body does not say, or move() does not go there.
    Why: run4, rounds 11 to 16: in 34 of 55 pours begun far the first turn stood in the FIRST answer, with the way there, 6 done; told were the ways only beside the mouth."""
    f = d.get("fits") or {}
    return there_at(sess, hand, d, g, r_lip, r, f.get("hand_at") or d["hand_at"], f.get("turn") or 0)


def there_at(sess, hand, d, g, r_lip, r, at, turn, leaned=None) -> list | None:
    """there() for the hand at `at`, turned by `turn` deg about the upright from how it is now; leaned: the whole turn as a matrix instead, d's tilt and lean as they are after it."""
    import copy

    import numpy as np

    from rua.skills import _clear_turn as CT

    stand = getattr(getattr(sess, "ad", None), "would_stand", None)
    if stand is None or not d.get("tilts"):
        return None
    at, D = np.asarray(at, float), CT._rz(turn) if leaned is None else np.asarray(leaned, float)
    (ph, R), lip = sess.bs.hand_pose(hand), np.asarray(d["lip"], float)
    p, R1 = at + D @ (np.asarray(ph, float) - np.asarray(g, float)), D @ np.asarray(R, float)
    seen, key = sess.ctx.setdefault("pour_there", {}), (hand, *(round(float(c), 2) for c in p), *(round(float(c), 2) for row in R1 for c in row), round(d["tilt"]), (d["tilts"] or {}).get("done_deg"))
    if key not in seen:
        s = stand(sess.bs, hand, p, R1)
        go = lambda v: [float(c) for c in D @ np.asarray(v, float)] if v else v      # noqa: E731
        lean = dict(d["lean"], **{k: go(d["lean"].get(k)) for k in ("toward", "about", "axis") if k in d["lean"]})
        way = lambda c: [float(x) for x in at + D @ (np.asarray(c, float) - np.asarray(g, float))]      # noqa: E731 - a point of the vessel, once it is there
        low = way(lip)
        if leaned is not None:                         # (the edge on the side it leans to is the lowest then, not the one that is so now)
            u = np.asarray(own_axis(sess), float) @ D.T
            low, lean = [float(c) for c in np.asarray(way(own_mouth(sess))) + r_lip * (u[2] * u - np.array([0.0, 0.0, 1.0])) / math.hypot(u[0], u[1])], d["lean"]
        x = None if s is None else copy.copy(sess)
        if x is not None:
            x.bs = s
        seen[key] = None if x is None else room(x, hand, dict(d, lean=lean, lip=low), r_lip, r, mouth=way(own_mouth(sess)))
    return seen[key]


def room(sess, hand, d, r_lip, r, mouth=None) -> list | None:
    """[(way in words, tilt the arm gets it to about the lip's lowest point, enough)] the way it leans, or each of four ways while it stands upright.  None: the body has no such reckoning.
    HOST2_POUR_CLEAR=1: a fourth entry, what would meet what there ('' = the joints end there, or nothing does)."""
    try:
        TR = importlib.import_module(type(sess.bs).__module__.rsplit(".", 1)[0] + ".tilt_room")
    except ImportError:
        return None
    TC = None
    if clear_on():
        try:
            TC = importlib.import_module(type(sess.bs).__module__.rsplit(".", 1)[0] + ".tilt_clear")
        except ImportError:                            # (a body without that reckoning: the joints alone, and said so)
            pass
        if TC is not None and not getattr(TC, "on", lambda: True)():      # a body whose reckoning has a switch of its own that is off: as a body without it
            TC = None
    reach = (lambda about, c, deg: met(TC.reach(sess.bs, hand, about, c, deg)) or TR.reach(sess.bs, hand, about, c, deg)) if TC else (lambda about, c, deg: TR.reach(sess.bs, hand, about, c, deg))
    t = (d.get("tilts") if on() else None) or of(sess, r) or {}
    if clear_on() and not t:                           # (it is empty: no way left to tell. next_g4 23:37, lab 1 k 273: "leans it forward to 2 deg and more" after 2 of 2 mL)
        return None
    need = min(150.0, float(t.get("hi_deg") or t.get("done_deg") or t.get("runs_deg") or 0.0) + 2.0)
    if need <= d["tilt"] or t.get("done_deg", 0.0) is None:
        return None
    k = d["lean"]
    if k.get("about"):
        ways = [("further that way", k["about"], d["lip"])]
    else:                                              # upright: the lowest point of the lip will be the one on that side of the mouth
        c = mouth or own_mouth(sess)
        ways = [(name, [-h[1], h[0], 0.0], [c[0] + r_lip * h[0], c[1] + r_lip * h[1], c[2]]) for name, h in WAYS]
    out = []
    for name, about, centre in ways:
        if k.get("axis"):                              # (a vessel that hangs 10 deg to one side: a turn by a about a level line leans it by other than 10 + a)
            deg, lean = by_turn(k["axis"], about, need)
            by = reach(about, centre, deg) if deg > 0.0 else 0.0
            got = lean(by) if by < deg - 0.5 else need
        else:
            by = reach(about, centre, need - d["tilt"])
            got = d["tilt"] + by
        out.append((name, min(got, need), got >= need - 0.5, *([getattr(by, "met", "")] if TC else [])))
    if ways_on() and k.get("about") and not out[0][2]:
        out += [q for q in others(d, need, lambda about, deg: reach(about, d["lip"], deg)) if q[2] or q[1] >= out[0][1] + BETTER_DEG]      # (by hand beside the pump: "further that way to 91 deg", and then two ways that end at 56 and 53)
        if TC:
            out = [q if len(q) > 3 else (*q, "") for q in out]
    if TC and getattr(TC, "along", None) and TC.along(sess.bs, hand):
        out = [(*q, 1) for q in out]                   # (HOST2_POUR_HELD: what the hand holds was counted: said in room_words)
    return out


class Deg(float):
    """Degrees of a turn; met: what ends it."""

    met = ""


def met(r) -> Deg | None:
    """tilt_clear's answer as degrees, with what would meet what in words."""
    if r is None:
        return None
    from rua.bodies._twohand.worldcontact import message, said
    from rua.host2 import one_word as OW

    x = Deg(max(r["deg"], 1e-6))
    part, thing = str(r.get("part") or ""), said(r.get("thing"))
    if os.environ.get("HOST2_MESSAGE_NAMES", "0") == "1":      # 12-24 (run5: 123 times "there the left shoulder meets Colliders/W2_1"): as the switch says such a name elsewhere
        thing = message({"message": str(thing)})
    x.met = f"there {part[5:] + ' itself' if part.startswith('held ') else 'the ' + OW.part_on_host(part)} meets {thing}" if part else ""      # (a wall of a cabinet, a shape of the pump by its owner's name, not "Geometry/base_link")
    return x


def by_turn(axis, about, need) -> tuple:
    """(the turn about the level line `about` that leans a vessel with this axis (foot to mouth) by need deg, {turn in deg: lean in deg})."""
    b = [float(c) for c in about]
    a = [float(c) / (math.sqrt(sum(float(x) ** 2 for x in axis)) or 1.0) for c in axis]
    h = (b[1], -b[0])                                  # the way that turn leans it
    fwd, r = a[0] * h[0] + a[1] * h[1], math.hypot(a[0] * h[0] + a[1] * h[1], a[2])
    at = math.degrees(math.atan2(fwd, a[2]))
    return math.degrees(math.acos(max(-1.0, min(1.0, math.cos(math.radians(need)) / max(r, 1e-6))))) - at, lambda x: math.degrees(math.acos(max(-1.0, min(1.0, r * math.cos(math.radians(at + x))))))


def others(d, need, reach) -> list:
    """The way it leans ends too early for the arm (run4 till 20:30: told in 20 of 73 pours: "further that way to 27 deg", and no word of where else): the two ways from here that lean it furthest, of three:
    back through upright and on, and to either side; each as ONE turn about the same point of the lip (21:17: at most two, short).  Rows as room()'s."""
    t, b, lean = d["lean"]["toward"], d["lean"]["about"], math.radians(d["tilt"])
    neg = lambda v: [-c + 0.0 for c in v]      # noqa: E731
    turn = need + d["tilt"]
    got = reach(neg(b), turn)
    rows = [(turn, neg(b), min(max(0.0, got - d["tilt"]), need), got >= turn - 0.5, getattr(got, "met", None))]
    x = math.cos(math.radians(need)) / math.cos(lean) if math.cos(lean) > 1e-3 else 2.0
    if abs(x) <= 1.0:                                  # (a turn about the direction it leans to: beyond this no such turn leans it far enough)
        turn = math.degrees(math.acos(x))
        for about in (neg(t), t):
            got = min(reach(about, turn), turn)
            rows.append((turn, about, math.degrees(math.acos(math.cos(lean) * math.cos(math.radians(got)))), got >= turn - 0.5, getattr(got, "met", None)))
    best = sorted(rows, key=lambda r: (not r[3], -r[2], r[0]))[:2]
    return [(f"turned {turn:.0f} deg about {v3(about)}", to, ok, *([m] if m is not None else [])) for turn, about, to, ok, m in best]


def own_mouth(sess) -> list:
    """The middle of the upright vessel's own mouth, action frame."""
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.skills import _facts as F, _reward as RW

    w = sess.ctx["pour_watch"]
    p, q = sess.inner.pose(w.src)
    a, z = PC.qapply(q, (0.0, 0.0, 1.0)), PC.profile(sess.inner.scene.assets[w.src])["z_lip"] - RW.base_offset(sess.inner, w.src)
    return [float(c) for c in F.at(sess, [float(x) + z * float(y) for x, y in zip(p, a)])]


def room_words(rows, hand, about="the lip's lowest point") -> str:
    """'about the lip's lowest point the left arm leans it further that way to 71 deg (joints alone, nothing in the way counted)'"""
    one = lambda name, got, ok, met="", _held=0: f"{name} to {got:.0f} deg" + (" and more" if ok else f" ({met})" if met else "")      # noqa: E731
    return f"turned about {about} the {hand} arm leans it " + ", ".join(one(*q) for q in rows) + \
        (" (what stands there now counted, and what the hand holds too)" if len(rows[0]) > 4 else " (what stands there now counted, without what the hand holds)" if len(rows[0]) > 3 else " (the joints alone, nothing in the way counted)")


def words(d, hand, to, num, xyz) -> str:
    """'tilted ..., its lip ... mm sideways ..., ...' for the [target] line and the start facts (made by the driver from the host's reading: no switch is asked here).  num, xyz: _now.py's."""
    n = (d.get("tilts") or {}).get("n", 0)
    k = f"{d['tilt']:.{n}f}" if n else num(d["tilt"])
    s = lean_words(d["lean"], k)
    lies = d["to_leans"] >= LEANS_DEG
    s += (f", {to} leans {d['to_leans']:.0f} deg" if lies else "") + f", its lip {num(d['side_mm']) if d.get('rim_mm') is None else format(d['rim_mm'], '.1f')} mm sideways from the {'middle of the mouth where that is now' if lies else 'mouth' + chr(39) + 's axis'}, "
    s += f"{num(abs(d['up_mm']))} mm {'above' if d['up_mm'] >= 0 else 'below'} {'it' if lies else 'the rim'}"
    s += f" (counts up to {num(d['limit_mm'])} mm)" if d.get("limit_mm") else ""
    if d.get("in_mm"):
        s += f"; it is inside {to}: {num(d['in_mm'])} of its {num(d['long_mm'])} mm are under the rim"
    return s + (f" ({'over' if (d['side_mm'] if d.get('rim_mm') is None else d['rim_mm']) <= d['open_mm'] else 'beside'} its opening of {format(d['open_mm'], '.1f').removesuffix('.0') if d.get('rim') else num(d['open_mm'])} mm radius)" if d.get("open_mm") and not lies and d["up_mm"] >= 0 else "") \
        + (f"; {to} stands {num(d['to_moved_mm'])} mm from where it was as the step began" if d.get("to_moved_mm") else "")


def to_leans_on() -> bool:
    """a receiver that leans by 5 deg or more, pushed or loose in its rack, silenced the hand's place over the mouth, what is in its way and how far the arm leans the vessel: 0 of 279 answers in run4 (rounds 46+),
    run5 (0 to 8) and the exam carried any of the three; 11 of these pours stood three answers or more in the hand beside such a mouth (5 to 34 deg), 1 done."""
    return on() and os.environ.get("HOST2_POUR_TO_LEANS", "0") == "1"


def stands(d) -> bool:
    """The receiver stands upright enough for the facts about the place over its mouth."""
    from . import true_mouth as TM

    if d["to_leans"] < LEANS_DEG or not to_leans_on():
        return d["to_leans"] < LEANS_DEG
    return d["to_leans"] < TO_LEANS_DEG and (TM.on() or d.get("foot_off_mm", 0.0) + NEAR_FOOT_MM <= d.get("open_mm", 0.0))      # (the lab counts what falls straight above the foot: no place over the real mouth is told that it counts beside)


def lean_over_words(d, does, xyz) -> str:
    """'; leaned 60 deg to the left it does, with the hand at [0.7, -0.07, 1.15], ypr [-20, 15, 1]'"""
    if "leaned" not in d:
        return ""
    k = d["leaned"]
    return f"; leaned {k['lean']:.0f} deg {k['way']} {does}, {k['at_mm']:.0f} mm above the rim, with the hand at {xyz(k['hand_at'])}, {ypr_words(d, k['ypr'])}{foot_words(k)}" if k else f"; nor leaned by {LEANS[0]:.0f} to {LEANS[-1]:.0f} deg to any side"


def else_words(d, hand, xyz) -> str:
    """'; over the same middle, but turned 60 deg about the upright to the left, with the hand at [0.7, -0.07, 1.15], yaw_deg 60, pitch_deg 0, roll_deg 0, turned about the lip's lowest point the right arm leans it forward
    to 92 deg and more'"""
    if "else" not in d:
        return ""
    k = d["else"]
    return f"; over the same middle, but turned {abs(k['turn'])} deg about the upright to the {'left' if k['turn'] > 0 else 'right'}, with the hand at {xyz(k['hand_at'])}, {ypr_words(d, k['ypr'])}, {room_words(k['rows'], hand)}" if k \
        else f"; over the same middle, at none of the other turns about the upright tried, in steps of 30 deg, does the {hand} hand stand clear and its arm lean it to where it starts to leave" \
        + (lean_over_words({**d, "leaned": k}, f"the {hand} hand stands clear over it", xyz) + (f", {room_words(k['rows'], hand)}" if k["rows"] else "") if (k := d.get("else_leaned")) else "")


def sides_words(rows, to, xyz, vec) -> str:
    """': leaned to the right it is at [0.840, 0.225, 1.104], from there to the middle of waste_1's mouth: [0.000, 0.055, -0.010]; leaned back at [...], from there [...]'"""
    return "".join(f"{'; ' if i else ': '}leaned {name} {'' if i else 'it is '}at {xyz(p)}, from there{'' if i else ' to the middle of ' + to + chr(39) + 's mouth'}: {vec(v)}" for i, (name, p, v) in enumerate(rows or []))


def place_words(d, hand, to, xyz, vec, num) -> str:
    s = f"the lip's lowest point is at {xyz(d['lip'])}, from there to the middle of {to}'s mouth: {vec([round(b - a, 3) for a, b in zip(d['lip'], d['mouth'])])}"
    if d.get("own_mouth"):
        s += f" (the middle of its own mouth is at {xyz(d['own_mouth'])}, its edge {num(d['edge_mm'])} mm from there: leaned another way, the edge on that side is the lowest point" + sides_words(d.get("sides"), to, xyz, vec) + ")"
    if d.get("hand_at"):
        s += f"; it is {'over the opening, but more than ' + num(d['most_mm']) + ' mm above the rim: liquid that leaves it there does not count' if d.get('most_mm') and d['side_mm'] <= NEAR * d.get('open_mm', 0.0) else ('only just' if d['side_mm'] <= d.get('open_mm', 0.0) else 'not') + ' over the opening now'}: it is over its middle, {num(d['at_mm'])} mm above the rim, once the {hand} hand is at {xyz(d['hand_at'])}, turned as now{foot_words(d)}"      # (the form that is not read as said of now: an earlier check, 11 of 11 against 1 of 24)
    elif d.get("no"):
        s += f"; it is not over the opening's middle now, and turned as now the {hand} hand does not fit over it: {d['no']}"
        if "fits" in d:
            f = d["fits"]
            s += f"; turned {abs(f['turn'])} deg about the upright to the {'left' if f['turn'] > 0 else 'right'} it does, with the hand at {xyz(f['hand_at'])}, {ypr_words(d, f['ypr'])}{foot_words(f)}" if f else "; nor at any turn about the upright"
            s += lean_over_words(d, "it does", xyz)
    elif "at_mm" in d:                                 # (only looked for beside the middle)
        s += f"; turned as now it cannot be over that middle: its own body would be in {to}" + lean_over_words(d, "it can", xyz)
    return s + (f"; {room_words(d['room'], hand, *([SIDE] if d.get('sides') else []))}" if d.get("room") else "") + (f"; once there, {room_words(d['there'], hand)}" if d.get("there") and (d.get("dead") or not d.get("room")) else "") + else_words(d, hand, xyz) + (ends_words(d["ends"], num) if d.get("ends") else "")


def start_line(sess, r, hand, src, to) -> str:
    """The line of the start facts: how the vessel stands to the mouth now."""
    from rua.skills import _now as NW

    d = now(sess, r, hand)
    s = f"Now {src} is {words(d, hand, to, NW.num, NW.xyz)}; {place_words(d, hand, to, NW.xyz, NW.vec, NW.num)}" if on() else room_words(d["room"], hand) if d.get("room") else ""
    return s[:1].upper() + s[1:] + "." if s else ""
