"""Korean-capable fonts for text drawn with PIL (videos, demo). Falls back to PIL's built-in font, so the
scripts run on any OS (Korean captions then show as boxes, numbers and class names stay readable)."""
import os

from PIL import ImageFont

# (regular, bold) per platform
CANDIDATES = [
    ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"),                       # Windows
    ("/System/Library/Fonts/AppleSDGothicNeo.ttc", "/System/Library/Fonts/AppleSDGothicNeo.ttc"),   # macOS
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
]
MPL_FAMILIES = ["Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic", "DejaVu Sans"]


def font_pair():
    for reg, bold in CANDIDATES:
        if os.path.exists(reg):
            return reg, bold if os.path.exists(bold) else reg
    return None, None


def truetype(size, bold=False):
    reg, bd = font_pair()
    if reg is None:
        return ImageFont.load_default(size)
    return ImageFont.truetype(bd if bold else reg, size)
