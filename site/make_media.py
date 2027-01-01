"""Labels the frames of make_media.mjs and packs them: media/fan.webp (animation for the README), fields.webp, card.jpg and poster.webp."""
import json
import sys
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

HERE, FRAMES = Path(__file__).parent / "media", Path(sys.argv[1])
font = lambda size, bold=False: ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family=["Noto Sans", "DejaVu Sans"], weight=600 if bold else 400)), size)
INK, INK2 = (238, 243, 250), (163, 176, 194)
about = json.loads((FRAMES / "labels.json").read_text())


def labelled(picture, head, *rest, size=1.0):
    d, x, y = ImageDraw.Draw(picture), 26 * size, picture.height - 62 * size
    d.text((x, y), head, INK, font(round(21 * size), True))
    d.text((x, y + 29 * size), "   ".join(rest), INK2, font(round(14.5 * size)))
    return picture


frames = []
for i, (head, value, *rest) in enumerate(about["labels"]):
    f = labelled(Image.open(FRAMES / f"f{i:04d}.png").convert("RGB"), head, value, *rest)
    note = f"MoldSolve   {about['cells']:,} cells"
    ImageDraw.Draw(f).text((f.width - 26, 24), note, INK2, font(14), anchor="ra")
    frames.append(f)
frames[0].save(HERE / "fan.webp", save_all=True, append_images=frames[1:], duration=round(1000 / about["fps"]), loop=0, quality=62, method=5)

stills = [("weld", "Weld lines", "where the fronts of neighbouring blades met"), ("sink", "Sink marks and voids", "thick joints stay hot and lack plastic"), ("mould", "Mould", "temperature and cooling channels"), ("warp", "Warpage", "40 times larger, glass: the intended shape")]
sheet = Image.new("RGB", (1680, 1060), (5, 7, 11))
for i, (name, *text) in enumerate(stills):
    sheet.paste(labelled(Image.open(FRAMES / f"{name}.png").convert("RGB").resize((836, 526), Image.LANCZOS), *text, size=1.25), (i % 2 * 844, i // 2 * 534))
sheet.save(HERE / "fields.webp", quality=84, method=6)

card = Image.open(FRAMES / "card.png").convert("RGB")
d = ImageDraw.Draw(card)
d.text((60, 205), "MoldSolve", INK, font(74, True))
for i, line in enumerate(("Injection moulding in 3-D:", "filling, packing, cooling, warpage.", "Open source, on your GPU.")):
    d.text((62, 318 + 42 * i), line, INK2, font(27))
card.save(HERE / "card.jpg", quality=90)
Image.open(FRAMES / "poster.png").convert("RGB").save(HERE / "poster.webp", quality=80, method=6)
for f in sorted(HERE.iterdir()):
    print(f"{f.name}: {f.stat().st_size / 1e3:.0f} kB")
