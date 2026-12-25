"""Draw the text panels of a guide: guide/<NAME>.json -> guide/<NAME>_<step>.png (1200 x 600).  Needs Pillow.

    python make_panels.py lab2_open_a_bottle [--font FILE.ttf]      (another font for text outside Latin, e.g. Chinese)
"""
import argparse
import json
import os

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guide")


def main():
    ap = argparse.ArgumentParser(description="Draw the text panels of a guide (guide/<NAME>.json) as pictures.")
    ap.add_argument("name")
    ap.add_argument("--font", default="DejaVuSans.ttf")
    a = ap.parse_args()
    from PIL import Image, ImageDraw, ImageFont
    with open(os.path.join(DIR, a.name + ".json"), encoding="utf-8") as fh:
        steps = json.load(fh)["steps"]

    def text(dr, xy, s, size, fill):
        while dr.textlength(s, font=ImageFont.truetype(a.font, size)) > 1100:     # a long line gets smaller, never cut
            size -= 2
        dr.text(xy, s, font=ImageFont.truetype(a.font, size), fill=fill)

    for k, s in enumerate(steps):
        im = Image.new("RGB", (1200, 600), (18, 28, 40))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 1199, 599], outline=(60, 220, 110), width=10)
        text(dr, (50, 40), s["title"], 64, (90, 255, 140))
        for i, line in enumerate(s["text"]):
            text(dr, (60, 155 + 88 * i), line, 52, (245, 245, 245))
        text(dr, (50, 540), f"Step {k + 1} / {len(steps)}", 30, (150, 170, 190))
        im.save(os.path.join(DIR, f"{a.name}_{k}.png"))
    print(f"{len(steps)} panels in {DIR}")


if __name__ == "__main__":
    main()
