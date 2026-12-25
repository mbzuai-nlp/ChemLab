"""HOST2_KEEP_STATE=1 (default 0; read by the DRIVER, step_session.run_snippet): a feedback that is too long is shortened where it says a thing twice, not cut off at its end.

What was wrong.  A feedback is cut at 4,000 characters, and its last lines are the last calls' and the two [state] lines: which hand is where, what it holds, how many robot calls are left.  In run4's first
two hours 79 of 7,533 feedbacks (run3 151 of 26,450) had no [state] line and most of them ended in the middle of a call's line ("7. turn(left, a"); they are the blocks with the most calls, in 21 of 1,068
tries.  A third to three quarters of such a feedback is the block's own print of the calls' outcomes, which the calls' lines below say again.

With the switch: the block's own print is shortened in its middle to what is left beside the other lines; only if that is not enough every line of the calls, and of those that did not run, is cut to the
same length.  [state], [stopped], [error] and the end of the step always stand whole.  A feedback that fits is not touched."""
from __future__ import annotations

import os

ENV = "HOST2_KEEP_STATE"
OWN = ("[output]", "[value]", "[locate]")        # what the block printed or returned itself
LEAST, CALL_LEAST = 240, 40                        # characters of the block's own print, and of a call's line, that stay in any case


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def middle(s: str, n: int) -> str:
    """s in at most n characters: its beginning and its end, and how much is left out between them."""
    if len(s) <= n:
        return s
    say = f" ..[{len(s) - n} characters of this print left out].. "
    k = max(0, n - len(say) - 8)
    return s[:k - k // 3] + say + (s[len(s) - k // 3:] if k // 3 else "")


def fitted(parts, limit: int) -> str:
    """The parts of a feedback as one text of at most `limit` characters."""
    whole = "\n".join(parts)
    if len(whole) <= limit:
        return whole
    parts = list(parts)
    own = [i for i, p in enumerate(parts) if p.startswith(OWN)]
    rest = len(whole) - sum(len(parts[i]) for i in own)
    if own:
        each = max(LEAST, (limit - rest) // len(own))
        for i in sorted(own, key=lambda i: len(parts[i])):                       # a short one leaves its room to the others
            parts[i] = middle(parts[i], each)
        whole = "\n".join(parts)
    if len(whole) <= limit:
        return whole
    at = next((i for i, p in enumerate(parts) if p.startswith("[robot calls]\n")), None)
    if at is not None:
        lines, over = parts[at].split("\n"), len(whole) - limit
        numbered = range(1, len(lines))                                       # the calls, and the line of those that did not run
        n = max((len(lines[j]) for j in numbered), default=0)
        while n > CALL_LEAST and sum(max(0, len(lines[j]) - n) for j in numbered) < over:
            n -= 10
        for j in numbered:
            if len(lines[j]) > n:
                lines[j] = lines[j][:n - 3] + " .."
        parts[at] = "\n".join(lines)
    return "\n".join(parts)[:limit]
