"""Generate a 4:1 contact footer banner for the ASPIRE poster.

Left: QR code (square)
Right: contact block (Rhea Labs, presenter, corresponding author, email, QR caption)
"""

from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

ASSETS = Path.home() / ".cursor/projects/Users-davidsilver-dev-papers-oocyte-results/assets"
QR_PATH = ASSETS / "qr-code-f4decbc7-a894-47dd-885c-df6c21020634.png"
OUT_DIR = Path("/Users/davidsilver/dev/papers/oocyte_results/aspire_poster")

# 4:1 banner. Design resolution: 3200 x 800 (print-quality at poster scale).
W, H = 3200, 800
MARGIN = 60
QR_SIZE = H - 2 * MARGIN  # 680 px, a square block on the left

BG = (255, 255, 255)
TEXT_DARK = (25, 35, 60)      # navy-ish, matches ASPIRE banner
TEXT_MUTED = (90, 95, 110)
ACCENT = (120, 100, 180)      # subtle purple, matches template element 2

FONT_PATH_BOLD = "/System/Library/Fonts/HelveticaNeue.ttc"
FONT_PATH_REG = "/System/Library/Fonts/HelveticaNeue.ttc"


def load_font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size, index=index)


def main() -> None:
    banner = Image.new("RGB", (W, H), BG)

    qr = Image.open(QR_PATH).convert("RGBA")
    qr = qr.resize((QR_SIZE, QR_SIZE), Image.LANCZOS)
    banner.paste(qr, (MARGIN, MARGIN), qr if qr.mode == "RGBA" else None)

    draw = ImageDraw.Draw(banner)

    accent_x = MARGIN + QR_SIZE + 50
    draw.rectangle(
        [accent_x, MARGIN + 20, accent_x + 6, H - MARGIN - 20],
        fill=ACCENT,
    )

    text_x = accent_x + 40
    text_top = MARGIN + 10

    f_caption = load_font(FONT_PATH_BOLD, 58, index=1)
    f_head = load_font(FONT_PATH_BOLD, 70, index=1)
    f_body = load_font(FONT_PATH_REG, 54, index=0)
    f_small = load_font(FONT_PATH_REG, 44, index=0)

    lines = [
        ("Scan for paper & live demo of the IVF calculator", f_caption, ACCENT),
        ("", None, None),  # spacer
        ("Contact", f_head, TEXT_DARK),
        ("David H. Silver, PhD  —  Corresponding author", f_body, TEXT_DARK),
        ("david.silver@rhea-fertility.com", f_body, TEXT_DARK),
        ("", None, None),
        ("Rhea Labs  ·  Rhea Fertility  ·  Singapore", f_small, TEXT_MUTED),
        ("Presented by Shawn Li  ·  shawn@rhea-fertility.com", f_small, TEXT_MUTED),
    ]

    y = text_top
    line_gap = 12
    for text, font, color in lines:
        if font is None:
            y += 32
            continue
        draw.text((text_x, y), text, font=font, fill=color)
        _, top, _, bottom = font.getbbox(text)
        y += (bottom - top) + line_gap

    out = OUT_DIR / "footer_banner.png"
    banner.save(out, dpi=(300, 300))
    print(f"Saved {out}  ({W}x{H}, aspect {W/H:.2f}:1)")


if __name__ == "__main__":
    main()
