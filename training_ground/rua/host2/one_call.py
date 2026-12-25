"""HOST2_ONE_CALL=1 (default 0; read by the simulator, session.act): a call that the driver has to ask twice costs one robot call, as it is told.

What was wrong.  A turn that the joints allow only in part, and a move that ends a few cm short, are refused as asked and asked again by the driver as far as they go (step_session.turn_part, move_part).
The model reads ONE line of it, and "N robot calls left" went down by TWO: 903 of 27,772 calls of run4's first hour, in one turn of ten, most of them at doors ("4 calls made, 55 of 60 left").  39 of the
104 tries that ended at the limit of 60 calls had made fewer than 60, up to 16 fewer; and with one call left the refusal used it up, so the part of the way that goes was never made.

With the switch the refusal is not charged, the call that follows it is.  Never two uncharged calls in a row.  Nothing else changes: what moves, what is told of a call, what the judge sees."""
from __future__ import annotations

import os

ENV = "HOST2_ONE_CALL"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def free(sess, action, out) -> bool:
    """Is this call the refused first half of one that the driver asks again at once?"""
    was, sess.last_free = getattr(sess, "last_free", False), False
    if not on() or was or out.get("status") != "refused":
        return False
    from .step_session import move_part, turn_part
    if turn_part(action, out) is None and move_part(action, out) is None:
        return False
    sess.last_free, sess.n_free = True, getattr(sess, "n_free", 0) + 1
    return True
