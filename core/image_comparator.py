"""Before/after image composition."""

from PIL import Image


def side_by_side(before: Image.Image, after: Image.Image) -> Image.Image:
    height = max(before.height, after.height)
    before = before.copy().resize((before.width, height), Image.Resampling.LANCZOS)
    after = after.copy().resize((after.width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (before.width + after.width, height), "black")
    canvas.paste(before, (0, 0))
    canvas.paste(after, (before.width, 0))
    return canvas
