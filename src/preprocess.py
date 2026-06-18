"""统一文本清洗：解码、空白、小写、可选去重键。"""
from __future__ import annotations

import re
import unicodedata


_WS = re.compile(r"\s+")
_EMAIL_LINE = re.compile(r"^From:\s.*$", re.MULTILINE)


def clean_text(text: str, lowercase: bool = True) -> str:
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = _EMAIL_LINE.sub(" ", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _WS.sub(" ", s).strip()
    if lowercase:
        s = s.lower()
    return s
