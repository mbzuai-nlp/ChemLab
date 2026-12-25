"""rows.py - one training row (CONTRACT section 6: one model call) -> what the trainer needs, with numpy and the tokenizer only.

encode(row) -> {"ids": prompt + reply without its last token, "cid": the same with every picture token replaced by a number made of the
picture's content (two prompts are "the same so far" only if their pictures are the same), "pos": [3, L] rotary positions,
"n_prompt", "reply_ids", "old_lp", "adv", "cls", "cut", "temperature", "images": [(key, first position, tokens, file)], "meta"}.
The prompt is the model's own chat template (enable_thinking False, generation prompt), as the server renders it; the reply ids and their
log-probs are the ones the server returned.  Old rows without `reply_ids` are tokenised (their `old_lp` is None)."""
from __future__ import annotations

import hashlib
import io
import json
import os

import numpy as np

from rl_model import MODEL

IMAGE_PAD, IM_END = 248056, 248046
MERGED = 32                                       # pixels per picture token and side: patch 16 x merge 2
MIN_PIXELS, MAX_PIXELS = 65536, 16777216          # preprocessor_config.json
_TOK = None


def tokenizer():
    global _TOK
    if _TOK is None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(MODEL)
    return _TOK


def picture_size(path):
    """(height, width) the model sees; the pilot's cameras (640 x 480) need no resizing."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    if h % MERGED == 0 and w % MERGED == 0 and MIN_PIXELS <= h * w <= MAX_PIXELS:
        return h, w
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    return smart_resize(h, w, factor=MERGED, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)


def load_picture(path):
    """uint8 [H, W, 3] at the size the model sees."""
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        h, w = picture_size(path)
        if im.size != (w, h):
            im = im.resize((w, h), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8).copy()


def picture_key(path):
    with open(path, "rb") as f:
        return int.from_bytes(hashlib.sha1(f.read()).digest()[:6], "big")          # 48 bits


def chat(messages):
    """the row's messages as the chat template wants them, and the picture files in order."""
    out, files = [], []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        blocks = []
        for b in c:
            if b["type"] == "text":
                blocks.append({"type": "text", "text": b["text"]})
            else:
                blocks.append({"type": "image"})
                files.append(b["path"])
        out.append({"role": m["role"], "content": blocks})
    return out, files


def prompt_ids(messages):
    """-> ids (picture tokens expanded), [(first position, tokens, grid h, grid w, file)]"""
    tok = tokenizer()
    msgs, files = chat(messages)
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = np.asarray(tok(text, add_special_tokens=False)["input_ids"], dtype=np.int32)
    at = np.nonzero(ids == IMAGE_PAD)[0]
    if len(at) != len(files):
        raise ValueError(f"{len(at)} picture places for {len(files)} pictures")
    parts, pics, prev, n = [], [], 0, 0
    for p, f in zip(at, files):
        h, w = picture_size(f)
        gh, gw = h // MERGED, w // MERGED
        parts += [ids[prev:p], np.full(gh * gw, IMAGE_PAD, dtype=np.int32)]
        n += p - prev
        pics.append((int(n), gh * gw, gh, gw, f))
        n += gh * gw
        prev = p + 1
    parts.append(ids[prev:])
    return np.concatenate(parts), pics


def positions(L, pics):
    """[3, L] rotary positions (transformers Qwen3_5Model.get_rope_index for text + still pictures)."""
    pos, cur, at = np.empty((3, L), dtype=np.int32), 0, 0
    for st, n, gh, gw, _ in pics:
        pos[:, at:st] = np.arange(cur, cur + st - at, dtype=np.int32)
        cur += st - at
        r, c = np.divmod(np.arange(n, dtype=np.int32), gw)
        pos[0, st:st + n], pos[1, st:st + n], pos[2, st:st + n] = cur, cur + r, cur + c
        cur += max(gh, gw)
        at = st + n
    pos[:, at:] = np.arange(cur, cur + L - at, dtype=np.int32)
    return pos


def encode(row):
    meta = row.get("meta") or {}
    pids, pics = prompt_ids(row["messages"])
    lp = row.get("reply_lp")
    if row.get("reply_ids") is not None:
        rep = np.asarray(row["reply_ids"], dtype=np.int32)
    else:                                                      # rows of the 12-21 pilot
        rep = tokenizer()(row["reply"], add_special_tokens=False)["input_ids"] + ([] if meta.get("finish") == "length" else [IM_END])
        rep, lp = np.asarray(rep, dtype=np.int32), None
    if lp is not None and len(lp) != len(rep):
        raise ValueError(f"{len(rep)} reply tokens but {len(lp)} log-probs")
    ids = np.concatenate([pids, rep[:-1]])
    cid, images = ids.astype(np.int64), []
    for st, n, _, _, f in pics:
        key = picture_key(f)
        cid[st:st + n] = -(key * 4096 + np.arange(n, dtype=np.int64) + 1)
        images.append((key, st, n, f))
    return {"ids": ids, "cid": cid, "pos": positions(len(ids), pics), "n_prompt": len(pids), "reply_ids": rep,
            "old_lp": None if lp is None else np.asarray(lp, dtype=np.float32), "adv": float(row.get("adv") or 0.0),
            "cls": meta.get("verb_class") or "?", "cut": meta.get("finish") == "length", "images": images,
            "temperature": float((meta.get("sampling") or {}).get("temperature") or 1.0), "meta": meta}


def code_start(ids) -> int:
    """The first token of the code block (its fence) in a reply; len(ids) when it has none."""
    tok = tokenizer()
    for i, x in enumerate(ids):
        t = tok.decode([int(x)])
        if "`" in t and "```" in tok.decode([int(y) for y in ids[max(0, i - 2):i + 1]]):
            while i > 0 and set(tok.decode([int(ids[i - 1])]).strip()) == {"`"}:              # a fence in several tokens begins with the first of them
                i -= 1
            return i
    return len(ids)


def encode_line(line):
    """for a process pool: a JSON line -> sample, or {"error"}"""
    try:
        return encode(json.loads(line))
    except Exception as e:                                     # noqa: BLE001  (one broken row never stops an update; it is counted)
        return {"error": f"{type(e).__name__}: {e}"[:200]}
