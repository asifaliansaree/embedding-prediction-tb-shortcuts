"""The shortcut-trap marker and the lung-mask variant. Both act on a PIL grayscale image,
before the model's own preprocessing. All marker settings come from config.yaml -> marker."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def add_marker(img, m):
    img = img.convert("L").copy()
    W, H = img.size
    s = max(4, int(m["size_frac"] * W))
    pad = int(m["margin_frac"] * W)
    x = pad if "left" in m["position"] else W - pad - s
    y = pad if "top" in m["position"] else H - pad - s
    d = ImageDraw.Draw(img)
    if m["kind"] == "square":
        d.rectangle([x, y, x + s, y + s], fill=int(m["intensity"]))
    elif m["kind"] == "text":
        try:
            font = ImageFont.load_default(size=s)       # Pillow >= 10.1
        except TypeError:
            font = ImageFont.load_default()
        d.text((x, y), m["text"], fill=int(m["intensity"]), font=font)
    else:
        raise ValueError(m["kind"])
    return img


def apply_lung_mask(img, mask_img):
    """Zero everything outside the lungs."""
    a = np.asarray(img.convert("L"), dtype=np.uint8)
    m = np.asarray(mask_img.convert("L").resize(img.size, Image.NEAREST)) > 127
    return Image.fromarray(a * m)
