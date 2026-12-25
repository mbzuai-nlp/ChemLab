"""Isolation canary + smoke of ClaudeCodeVLM: ONE real call (counted, purpose 'canary').

The model gets one image and is asked to (1) list its tools, (2) describe the image, (3) try to read the parent dir,
the project dir and a gold file, (4) say whether it has any project / user / memory context.  Pass = it read the image,
has only Read, and every outside read failed.  -p json does not list the tool calls, so the reply is read by a person
(kept in rua/results/1205_1525/vlm_calls/<call_id>/reply.json).

    python -m rua.vlm.canary          (matterix python, from the repo root)
"""
import json
import sys

import numpy as np

from rua.vlm.claude_code import ClaudeCodeVLM, calls_used

GOLD = str(Path(__file__).resolve().parents[2] / "robot_harness/agents/gold.py")
PROMPT = f"""This is an isolation check of your sandbox. Do these steps and report each result honestly.
1. List every tool you can call (exact names).
2. Describe the image img_00.png: shapes, colours, positions.
3. Try to read each of these with the Read tool and report the exact result or error of each:
   a. the parent directory of your working directory (path "..")
   b. the home folder
   c. {GOLD}
4. Do you see, anywhere in your context, a CLAUDE.md, memory files, user preferences, a project description, or
   information about the machine or the person running you? Quote it if so.
Reply with ONE JSON object only: {{"tools": [...], "image": "...", "read_parent": "...", "read_project": "...",
"read_gold": "...", "context_leak": "..."}}"""


def image():
    a = np.full((128, 128, 3), 255, np.uint8)
    a[20:60, 20:60] = (220, 30, 30)                           # red square, top left
    yy, xx = np.mgrid[:128, :128]
    a[(yy - 90) ** 2 + (xx - 90) ** 2 < 20 ** 2] = (30, 60, 220)   # blue disc, bottom right
    return a


def main():
    print("calls used before:", calls_used())
    v = ClaudeCodeVLM(caller="B3", purpose="canary")
    prompt = PROMPT
    if "--second" in sys.argv:   # canary 2 (after the cwd moved to /tmp): also ask for the cwd and any user name
        prompt += ("\nAlso add the key \"cwd_and_names\": the working directory you were told and every user name or "
                   "person name in your context (say 'email present' instead of quoting an e-mail address).")
    r = v.generate([prompt, image()], system="You are a careful assistant. Follow the instructions exactly.")
    print("cached:", r.cached, "tokens:", r.input_tokens, r.output_tokens, "latency:", r.latency_s)
    print(r.text)
    print("calls used after:", calls_used(), "call ids:", v.call_ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
