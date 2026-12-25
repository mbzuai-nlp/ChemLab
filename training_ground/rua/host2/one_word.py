"""one_word.py: HOST2_ONE_WORD=1 (default 0): one feedback says one thing once.  Measured on the host, worded from the fields it hands over: a driver
without the switch words them all the same; without the fields every line is as it was.

What contradicted itself (17,302 turns of run3; an earlier version's trip):
1. "its fingers grip X, which something else still carries" beside "[target] X: in the right hand": in 570 of the 593 such states of the steps other than a pick.  The first is gripped-but-not-held (0.3 N
   from anything else), the second gripped or held.  Now both go by the share of its weight that the robot carries (Session.lifted_share, as left_behind.py): all of it, a part, none.
2. "X itself hangs in the same hand with nothing else carrying it" (skills/uncap/scene.py grip_why) asked the grip, not the hold: said of bottles that stood.
3. "(hand open 177 mm) would be 35 mm inside the valve head; there the hand stands clear in the shape power open 150 to 177 mm": the opening was the one AFTER the move, the way had been judged with
   the fingers blocked at 46 mm (34 of 114 such lines of run3, 4 of 7 of the trip); the openings do not count the robot itself ("inside the robot's torso", ad.openings: ~sc.own); and they are asked
   after the move, when the hand may have pushed the thing (13 of 114).  What is left at the edge of the two measures (6 mm of air against 4 mm of overlap) is not said of that shape at all.
   "N mm inside" is the overlap itself, the way back to clear air a number of its own (rua/bodies/_twohand/around.py, back_mm).
4. "thumb, index, middle stopped on the valve head of cyl_h2_1; holding nothing" for the knob, the wheel and the fixed body alike, and with the knob gripped too: of 57 such closings of run3 with the state
   right behind them 47 had not the knob or wheel between thumb and finger, the other 10 had, and read "holding nothing".  Now the piece by its name, and the hand in the words of its [state].
5. A loose cap that a finger pushed along: the [target] line had its new place, no call said that it had moved (0 of 2,942 "was moved" lines of run3 and run4 name a cap), and the policy went on to the
   old place (run4 slot23 k227: 27 mm: one more closing on air, then a grip on the cap's edge that was lost).  Now "in this call acid_2pct_cap was moved 27 mm", as for the container.
6. "the held cap would be 10 mm inside bottle_100ml_1" at the place the same feedback names for the thread start: over_its_mouth().
7. "the container turned 92 deg along with it, which the thread does not count" while it had cost the count 107 deg: thread_back().
9. A stopped turn's message cut in the middle of a word: whole().  10. A lift that left a bottle behind of which the hand had the glass and the cap between its fingers (left_behind.py _pair: 11 of 12
   such lifts of run4 left it, no line said so), and "did not come with it" of a cap that had come along (1 of 99).
8. "in the left hand, 42 mm above where it stood, tilted 90 deg" of a bottle that lay on the bench with fingers on it (142 of 237 such lines): the height is its own half width (skills/_now.py _stands).
11. Read live, 12-23 20:30 to 20:52 (slot 73, 13 recorded programs of run4 with an earlier version's switches) and in 3,571 turns through the driver: a stopped turn's degrees twice, in one grip too ("turned 15 deg of
   the 70 deg asked: .. allow 15 deg of it from that pose; turned 15.0 deg (commanded 15)"): stopped_turn().  A note in brackets up to eleven times in one feedback (329 times too many in 88 of 3,571: "its
   turn is kept"), and a call told word for word as the one before (153 of 29,275 calls of run4): once().  "gets at best to x nowhere palm right": reach().  "up to 87 mm is no fault" beside a bottle that
   lies (57 of 496 such lines, 12 tries; a bottle that lies when the uncap ends is TIPPED): fallen().
Said twice, and the cap's turn in one call beside its whole count: the HOST2_TURN_SAID.  The doors' lines: an earlier check (skills/door)."""
from __future__ import annotations

import os
import re

ALL, NONE = 0.9, 0.1                                   # (left_behind.grip_words: "all of its weight" from 0.9 on)


def on() -> bool:
    return os.environ.get("HOST2_ONE_WORD", "0") == "1"


# ------------------------------------------------------------------------------------------ on the host
def share(sess, name) -> float | None:
    """The part of a gripped container's or tool's weight that the robot carries now, 0 to 1.  None: switched off, a cap (its thread carries it without a contact), or no reading."""
    if not on() or not name or str(name).endswith("_cap"):
        return None
    try:
        if sum(sess.ad.gripped(sess.bs, h) == name for h in ("left", "right")) > 1:      # the share is the robot's: with both hands on it no hand's own
            return None
        return round(min(1.0, max(0.0, float(sess.bs.lifted_share(str(name))))), 2)
    except Exception:  # noqa: BLE001 - a word for the line, never the end of a motion
        return None


def of_hand(sess, name, hand) -> float | None:
    """share() of a thing that this hand grips and does not hold alone; None when it holds it."""
    if not on() or hand not in ("left", "right"):
        return None
    try:
        return None if str(sess.ad.holding(sess.bs, hand) or "") in (str(name), f"{name}_cap") else share(sess, name)
    except Exception:  # noqa: BLE001
        return None


def begin(sess, a) -> dict | None:
    """What a move's line needs from before it: how open the hand was."""
    if not on():
        return None
    c, d = a.get("control"), {}
    try:
        if c in ("move", "move_both"):
            d["open_m"] = {h: round(float(sess.ad.opening(sess.bs, h)), 4) for h in (("left", "right") if c == "move_both" else (a["hand"],))}
    except Exception:  # noqa: BLE001
        pass
    if (cap := loose_cap(sess)) is not None:
        d["cap"] = cap
    return d


def loose_cap(sess) -> dict | None:
    """Where the cap of an uncap's or recap's container is now: {name, p, own (the container's place), tilt, held} in the room, or None (no such step, no reading)."""
    if (sess.step or {}).get("verb_class") not in ("uncap", "recap"):
        return None
    try:
        from rua.isaac import checks as CH
        n = CH.scene_name(sess.inner, (sess.ctx or {}).get("container") or sess.step.get("container"))
        (p, q), (o, _q) = sess.inner.pose(f"{n}_cap"), sess.inner.pose(n)
        return {"name": f"{n}_cap", "p": [float(c) for c in p], "own": [float(c) for c in o], "tilt": float(sess.inner.tilt_deg(q)),
                "held": bool(sess.inner.held(f"{n}_cap")) or any(sess.ad.gripped(sess.bs, h) == f"{n}_cap" for h in ("left", "right"))}
    except Exception:  # noqa: BLE001 - a fact for the feedback line, never the end of a motion
        return None


def cap_moved(a, b) -> dict | None:
    """What one call did to a cap that no hand had before or after it, as session.py's "item" (step_session._item_moved words it); None: a hand had it, or it only went along with its container."""
    if not a or not b or a["held"] or b["held"]:
        return None
    far = lambda k: [y - x for x, y in zip(a[k], b[k])]       # noqa: E731
    mm = lambda v: 1e3 * sum(c * c for c in v) ** 0.5         # noqa: E731
    if mm([x - y for x, y in zip(far("p"), far("own"))]) < 3.0:
        return None
    return {"name": b["name"], "moved_mm": round(mm(far("p")), 1), "tilt_deg": 0.0, "tilt0_deg": 0.0, "held": False}


def piece(c) -> str | None:
    """The piece of a gas cylinder's valve head a contact is on ("the adjusting knob", "the handwheel", "the valve's fixed body"); None: another thing, or switched off."""
    if not on():
        return None
    from rua.skills.door.facts import head_piece
    return head_piece(c)


STATE_KEYS = ("between", "one_side", "each_on")       # what a hand has besides a thing it grips: the call's line says it as the [state] line does


def end(out, was, sess=None) -> None:
    if was is not None and isinstance(out, dict):
        c0 = was.pop("cap", None)
        if c0 and (m := cap_moved(c0, loose_cap(sess))):
            was["cap_moved"] = m
        out["one_word"] = was


# ------------------------------------------------------------------------------------------ the words
def state_words(name, part) -> str:
    """The hand's own line."""
    if part is None or part <= NONE:
        return f"its fingers grip {name}, which something else still carries"
    if part >= ALL:
        return f"its fingers grip {name} and carry all of its weight, something else presses on it too"
    return f"its fingers grip {name} and carry {100 * part:.0f} % of its weight, something else the rest"


def target_words(hand, part) -> str:
    """The thing's own line: in which hand."""
    if part is None or part >= ALL:
        return f"in the {hand} hand"
    return f"gripped by the {hand} hand, " + ("something else still carries it" if part <= NONE else f"which carries {100 * part:.0f} % of its weight")


def open_words(out, hand, now_m) -> str:
    """' (hand open 46 mm, 177 mm after the move)': the opening the way was judged with."""
    was = ((out.get("one_word") or {}).get("open_m") or {}).get(hand)
    if was is None:
        return f" (hand open {1e3 * now_m:.0f} mm)" if now_m else ""
    return f" (hand open {1e3 * was:.0f} mm" + (f" as the move began, {1e3 * now_m:.0f} mm now" if now_m and abs(now_m - was) > 0.005 else "") + ")"


def clear(out, hands, part, thing, moved, fits) -> tuple:
    """(the words before 'the hand stands clear', the shapes to name) for the openings asked after a move that ended at a goal inside something; the shapes None: nothing is said of them.
    fits: the words of the shapes of out['clear_open'] that have an opening, in their order."""
    if "one_word" not in out:
        return "there", fits
    if str(thing).startswith("the robot"):
        return "there, the robot itself not counted,", fits
    if moved:
        return "there, as things stand now,", fits
    h = str(part).split("_")[0]
    was, s = (out["one_word"].get("open_m") or {}).get(h), ((hands or {}).get(h) or {}).get("shape")
    s = "power" if s == "open" else s
    r = [k for k, v in (out.get("clear_open") or {}).items() if v]
    if was is None or s not in r or len(r) != len(fits):
        return "there", fits
    v = out["clear_open"][s]
    if not min(v) - 0.003 <= was <= max(v) + 0.003:
        return "there", fits
    left = [w for k, w in zip(r, fits) if k != s]
    return "there", left or None


THREAD_BACK_DEG = 15.0


def thread_back(t, b, c) -> str:
    """The hand turned a cap by t, the container turned by b and the cap by c (deg about the vertical, + counter-clockwise): the words when that took the cap BACK on its thread, else ''.  What the thread
    counts is the cap against the container: with the thumb on the bottle the bottle went round under a cap that stood still, "the container turned 92 deg along with it, which the thread does not count"
    was said, and the count fell from 384 to 277 (run4 slot3 k79; 9 of 94 such lines of the recaps of run3 and run4)."""
    way = 1.0 if t > 0 else -1.0
    gone = (float(c) - float(b)) * way
    if gone > -THREAD_BACK_DEG or float(b) * way <= 0.0:
        return ""
    return f"; the container turned {abs(b):.0f} deg that way under the cap, the cap itself {max(0.0, c * way):.0f} deg: on its thread the cap went {-gone:.0f} deg back"


def whole(out, m, most=200, room=400) -> str:
    """A stopped turn's message.  Cut at 200 letters it ended in the middle of a word ("has gone 3 mm and 0 deg since the motion began, pressed o; about that axis ..": 5 lines of run4)."""
    if "one_word" not in out or len(m) <= most:
        return m[:most]
    return m if len(m) <= room else m[:room].rsplit(", ", 1)[0]


_TWICE = re.compile(r"(?:^|; )turned -?[\d.]+ (?:of -?[\d.]+ deg(?: in \d+ grips)?|deg \(commanded -?[\d.]+\))$")


def stopped_turn(out, m) -> str:
    """'; ' and why a turn stopped.  The line has begun with "turned N deg [in G grips]" and names the angle that was asked: the message's own count of both is left out."""
    if "one_word" not in out:
        return f"; {whole(out, m)}"
    m = _TWICE.sub("", str(m))
    m = "" if re.fullmatch(r"\d+ grips", m) else whole(out, m)
    return f"; {m}" if m else ""


_NOTE = re.compile(r" \[([A-Za-z](?:[^\[\]]|\[[^\[\]]*\])*)\]$")          # step_session.say(): the notes stand at the end of the call's line (a place, [0.5, 0.1, 1.0], is none)


def once(calls, said) -> list:
    """The calls' lines of one feedback: a note in brackets that an earlier call of the block has already is only pointed to, and so is a whole line that is word for word the one before.  said: the host
    has the switch on (any outcome with "one_word").  The numbers of the calls stay."""
    if not said:
        return list(calls)
    out, notes, run = [], {}, 0
    for i, c in enumerate(calls):
        if i and c == calls[i - 1]:
            run = run or i
            out.append(f"the same as call {run}, word for word")
            continue
        run, m = 0, _NOTE.search(c)
        if m:
            kept = m[1].endswith("its turn is kept")
            key = re.sub(r"\(\d+ deg off", "(N deg off", m[1])
            if key in notes:
                short = f" [{'its turn is kept ' if kept else 'turned ' if 'the hand is turned to' in m[1] else ''}as in call {notes[key]}]"
                c = c[:m.start()] + short if len(short) < len(m[0]) else c
            else:
                notes[key] = i + 1
        out.append(c)
    return out


def reach(out) -> str:
    """'x 0.70 palm left, 0.60 palm down (both fingers forward), nowhere fingers down' (the body's words of how far ahead the grip point gets at one height and side): with "nowhere" in it ("to x nowhere
    palm right, 0.59 palm down ..": 17 lines in 8 tries of run4) the pointings that get there first, the others after them."""
    s = str(out.get("reach_x") or "")
    if "one_word" not in out or "nowhere" not in s:
        return s
    parts = s.removeprefix("x ").split(", ")
    yes, no = [p for p in parts if not p.startswith("nowhere ")], [p.removeprefix("nowhere ") for p in parts if p.startswith("nowhere ")]
    return ("x " + ", ".join(yes) + "; not at all " if yes else "no x at all ") + " or ".join(no)


def fallen(d) -> bool:
    """A container that has fallen over (skills/_now.py _thing): how far it stands from its place is then not what counts."""
    return on() and (d.get("how") == "lying" or float(d.get("tilt") or 0.0) >= 60.0)


def over_its_mouth(out) -> bool:
    """A held cap called "10 mm inside" its own container at the very place the [target] line gives for the thread start (run3 58 times, run4 5): the path finder's cover of a held thing is filled
    (balls), the cap itself is a hollow ring that goes over the mouth.  Not said then, unless the move ended for that reason alone."""
    g = out.get("goal_inside") or {}
    part = str(g.get("part") or "")
    return "one_word" in out and out.get("reason") != "goal_inside" and part.startswith("held ") and part.endswith("_cap") and part[5:-4] == str(g.get("thing"))


def back(d) -> str:
    """' (clear of it 35 mm away from there)' behind 'N mm inside X': how far off the hand, turned so, has 6 mm of air round it (the back_mm; only then the host gives it)."""
    return f" (clear of it {float(d['back_mm']):.0f} mm away from there)" if isinstance(d, dict) and d.get("back_mm") else ""


def part_name(out, part) -> str:
    """The name of the part that would be inside something: a link of the robot in words; a held thing by its OWN name (an earlier check: "the held acid 2pct bench" is no name the model can use in a call:
    run4's replies had it 153 times in the recorded tries read here)."""
    part = str(part)
    if "one_word" in (out or {}):
        return part if part.startswith("held ") else link_words(part)
    return part.replace("_link", "").replace("_", " ")


_DIGIT = re.compile(r"(left|right) hand (thumb|index|middle|ring|pinky) (\d)")


def own_words(link) -> str:
    """a hand's link that is named in another way than the first body's ("right hand middle 0"), in the words its own body has for it (rua/bodies/<body>/link_words.py); else ''."""
    from rua.bodies.unitree_h2plus import link_words as H2

    return H2.say(link)


def link_words(part) -> str:
    """A link of the robot as a reader has it: "right hand thumb 2" -> "end of the right thumb", "right hand middle 0" -> "root of the right middle finger", "right wrist yaw" -> "right wrist" (an earlier check,
    21:23: "the right wrist yaw would be 26 mm inside" reads as an angle, and "middle 0" is explained nowhere: 3,150 such names in the 1,549 recorded tries read here)."""
    s = str(part).replace("_link", "").replace("_", " ")
    if w := own_words(s):
        return w
    m = _DIGIT.fullmatch(s)
    if m:
        h, d, n = m[1], m[2], int(m[3])
        return f"{'end' if n == (2 if d == 'thumb' else 1) else 'root'} of the {h} {d}" + ("" if d == "thumb" else " finger")
    return re.sub(r"\b(wrist|shoulder) (?:yaw|pitch|roll)$", r"\1", s)


def part_on_host(part) -> str:
    """part_name() where the simulator words the line itself ([target], a tool's end): by its own setting."""
    return part_name({"one_word": 1} if on() else {}, part)


def units(line, was_said) -> str:
    """[state]: "lean 7.71, turn -14.66 deg": the lean's unit too."""
    return re.sub(r"(\blean -?[\d.]+), turn ", r"\1 deg, turn ", line) if was_said else line


def valve_head(line) -> str:
    """A gas cylinder's valve block, regulator body and gauges are one body.  The facts called it "the valve of cyl_n2_rb" (its shapes) and "the valve head of cyl_n2_rb" (the way in), beside "Open the valve
    of cyl_n2_rb", which asks for the handwheel (rehearsal of next_g4, 45 first messages: 19 and 4).  Only where a line names what stands there, in brackets."""
    if not on():
        return line
    return re.sub(r"\(the valve of (?=cyl_\w+\))", "(the valve head of ", line).replace("(the regulator_knob of cyl_", "(the regulator knob of cyl_")


def room_words() -> str:
    """The fixed shapes of the room, which carry no names of their own (benches, walls, shelves in one).  It was "the room's bench, wall or shelf" once and "the room" from then on (first_text._named), which
    an earlier check read in 14 of 36 first messages in five senses; the replies say "the bench or another fixed part of the room" for the same shapes."""
    return "a fixed part of the room" if on() else "the room's bench, wall or shelf"
