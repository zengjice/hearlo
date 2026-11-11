"""Read selected public AliMeeting ZIP members with bounded HTTP range transfers."""

import io
import json
import math
import re
import unicodedata
import urllib.request


CATALOG_URL = "https://modelscope.cn/api/v1/datasets/modelscope/AliMeeting/oss/tree/?Revision=master&MaxLimit=10&Recursive=true"

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
INTERVAL = re.compile(r'\s*intervals\s*\[(\d+)\]:\s*xmin\s*=\s*(' + NUMBER +
                      r')\s*xmax\s*=\s*(' + NUMBER + r')\s*text\s*=\s*"((?:[^"]|"")*)"\s*')
HOMOGRAPHS = ("金额", "营业额", "额度", "额外", "超额", "名额", "余额", "额定", "额头", "限额", "全额", "差额")


def parse_textgrid(data):
    text = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    if not text.startswith('File type = "ooTextFile"') or 'Object class = "TextGrid"' not in text:
        raise ValueError("Expected long-format Praat TextGrid")
    count = list(re.finditer(r"intervals:\s*size\s*=\s*(\d+)", text))
    if len(count) != 1 or not re.search(r"tiers\?\s*<exists>\s*size\s*=\s*1\s", text):
        raise ValueError("Expected a single near-field interval tier")
    header = text[:count[0].start()]
    if 'class = "IntervalTier"' not in header:
        raise ValueError("Expected interval tier")
    bounds = re.search(r"xmin\s*=\s*(" + NUMBER + r")\s*xmax\s*=\s*(" + NUMBER + r")", header)
    if not bounds:
        raise ValueError("Missing TextGrid bounds")
    lower, upper = map(float, bounds.groups())
    if not math.isfinite(lower) or not math.isfinite(upper) or not 0 <= lower < upper:
        raise ValueError("Invalid TextGrid bounds")
    rows = []
    position = count[0].end()
    for match in INTERVAL.finditer(text, position):
        if text[position:match.start()].strip():
            raise ValueError("Unparsed TextGrid interval content")
        index, start, end, content = match.groups()
        start, end = float(start), float(end)
        if int(index) != len(rows) + 1 or not lower <= start < end <= upper + 1e-6:
            raise ValueError("Invalid TextGrid interval index or time")
        rows.append({"index": int(index), "start": start, "end": end, "text": content.replace('""', '"')})
        position = match.end()
    if text[position:].strip() or len(rows) != int(count[0].group(1)):
        raise ValueError("Incomplete TextGrid intervals")
    return {"start": lower, "end": upper, "intervals": rows}


def candidate_occurrences(interval):
    text = interval["text"]
    stripped = "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))
    rows = []
    for offset, character in enumerate(text):
        if character not in "呃额":
            continue
        lexical = any(match.start() <= offset < match.end()
                      for word in HOMOGRAPHS for match in re.finditer(re.escape(word), text))
        rows.append({"character": character, "character_offset": offset,
                     "candidate_kind": "lexical_homograph_candidate" if lexical else "filler_candidate",
                     "isolated_token": stripped == character,
                     "utterance_start": interval["start"], "utterance_end": interval["end"],
                     "utterance_text": text, "boundary_reviewed": False, "usage_reviewed": False})
    return rows


def archive_location(name):
    with urllib.request.urlopen(CATALOG_URL, timeout=30) as response:
        catalog = json.load(response)
    return next(item for item in catalog["Data"] if item["Key"] == name)


class RangeReader(io.RawIOBase):
    def __init__(self, url, size, budget=8 * 1024 * 1024):
        super().__init__()
        self.url = url
        self.size = size
        self.budget = budget
        self.position = 0
        self.transferred = 0
        self.etag = None

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek origin")
        position = offset + (0 if whence == 0 else self.position if whence == 1 else self.size)
        if not 0 <= position <= self.size:
            raise ValueError("Seek outside remote archive")
        self.position = position
        return position

    def read(self, count=-1):
        if count < 0:
            count = self.size - self.position
        count = min(count, self.size - self.position)
        if count == 0:
            return b""
        if self.transferred + count > self.budget:
            raise ValueError("Archive range-transfer budget exceeded")
        start, end = self.position, self.position + count - 1
        headers = {"Range": f"bytes={start}-{end}"}
        if self.etag:
            headers["If-Match"] = self.etag
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=30) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                raise ValueError("Server did not honor exact archive range")
            etag = response.headers.get("ETag")
            if self.etag is not None and etag != self.etag:
                raise ValueError("Archive changed during range reads")
            self.etag = etag
            data = response.read(count + 1)
        if len(data) != count:
            raise ValueError("Unexpected archive range size")
        self.position += count
        self.transferred += count
        return data
