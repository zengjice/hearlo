#!/usr/bin/env python3
"""Fetch one licensed Mandarin pilot recording without downloading the 24GB archive."""

import argparse
import json
from pathlib import Path
import tarfile
import urllib.request
import wave

from prepare import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/baseline"))
    args = parser.parse_args()
    resource = json.loads(Path(__file__).with_name("resources.json").read_text())["subsets"][0]
    target = args.cache / "alimeeting" / resource["name"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        limit = resource["archive_prefix_limit_bytes"]
        request = urllib.request.Request(resource["archive_url"], headers={"Range": f"bytes=0-{limit - 1}"})
        with urllib.request.urlopen(request, timeout=30) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith("bytes 0-"):
                raise RuntimeError("Server must honor the bounded archive-prefix request")
            with tarfile.open(fileobj=response, mode="r|gz") as archive:
                for member in archive:
                    if member.name != resource["member"]:
                        continue
                    if not member.isfile() or member.size > limit:
                        raise ValueError("Unexpected pilot member")
                    partial = target.with_suffix(".partial")
                    with archive.extractfile(member) as source, partial.open("wb") as output:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            output.write(block)
                    if sha256(partial) != resource["sha256"]:
                        raise ValueError("AliMeeting member checksum mismatch")
                    partial.replace(target)
                    break
                else:
                    raise RuntimeError("Pilot member not present in bounded archive prefix")
    if sha256(target) != resource["sha256"]:
        raise ValueError("AliMeeting member checksum mismatch")
    with wave.open(str(target)) as source:
        metadata = {**resource, "duration_seconds": source.getnframes() / source.getframerate(),
                    "sample_rate": source.getframerate(), "channels": source.getnchannels(),
                    "sample_width": source.getsampwidth(), "filler_labels_available": False}
    target.with_suffix(".source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"verified": str(target), "duration_seconds": metadata["duration_seconds"],
                      "license": resource["license"], "filler_labels_available": False}))


if __name__ == "__main__":
    main()
