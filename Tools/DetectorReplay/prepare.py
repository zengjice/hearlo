#!/usr/bin/env python3
"""Download pinned public resources and derive provisional AMI word labels."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request
import wave
import xml.etree.ElementTree as ET
from zipfile import ZipFile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(cache):
    manifest = json.loads(Path(__file__).with_name("resources.json").read_text())
    cache.mkdir(parents=True, exist_ok=True)
    for resource in manifest["resources"]:
        path = cache / resource["name"]
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".partial")
            urllib.request.urlretrieve(resource["url"], partial)
            if sha256(partial) != resource["sha256"]:
                raise ValueError(f"Checksum mismatch: {partial}")
            partial.replace(path)
        if sha256(path) != resource["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        print(json.dumps({"verified": resource["name"], "license": resource["license"]}), flush=True)

    model_archive = cache / manifest["resources"][0]["name"]
    with tarfile.open(model_archive) as archive:
        archive.extractall(cache, filter="data")

    events = []
    custom_events = []
    phrases = ["okay", "remote control", "television", "battery", "buttons", "design", "project", "interface",
               "new project", "good idea", "I think", "you know", "actually", "basically", "sort of", "kind of",
               "for example", "technical", "feature", "thank you"]
    with ZipFile(cache / "ami_public_manual_1.6.2.zip") as archive:
        (cache / "AMI-LICENCE.txt").write_bytes(archive.read("LICENCE.txt"))
        for speaker in "ABCD":
            name = f"words/ES2002a.{speaker}.words.xml"
            words = [word for word in ET.fromstring(archive.read(name)) if word.tag == "w" and word.attrib.get("punc") != "true"]
            for word in words:
                text = (word.text or "").strip().lower()
                if word.tag != "w" or text not in {"um", "uh", "erm", "er"}:
                    continue
                start, end = float(word.attrib["starttime"]), float(word.attrib["endtime"])
                if end <= start:
                    continue
                events.append({"id": word.attrib["{http://nite.sourceforge.net/}id"],
                               "speaker": speaker, "keyword": text, "start": start, "end": end,
                               "boundary_reviewed": False, "usage_reviewed": False})
            for phrase in phrases:
                parts = phrase.lower().split()
                for index in range(len(words) - len(parts) + 1):
                    chunk = words[index:index + len(parts)]
                    if [(word.text or "").lower() for word in chunk] != parts:
                        continue
                    start, end = float(chunk[0].attrib["starttime"]), float(chunk[-1].attrib["endtime"])
                    if end <= start or any(float(b.attrib["starttime"]) - float(a.attrib["endtime"]) > .5 for a, b in zip(chunk, chunk[1:])):
                        continue
                    custom_events.append({"id": f"{speaker}-{index}-{phrase}", "speaker": speaker,
                                          "keyword": phrase.lower().replace(" ", "_"), "start": start, "end": end,
                                          "boundary_reviewed": False, "usage_reviewed": False})
    events.sort(key=lambda event: (event["start"], event["end"]))
    with wave.open(str(cache / "ES2002a.Mix-Headset.wav")) as source:
        duration = source.getnframes() / source.getframerate()
    labels = {"schema_version": 1, "session": "ES2002a", "language": "en",
              "split": "pilot", "duration_seconds": duration,
              "license": "CC-BY-4.0", "attribution": "AMI Consortium, AMI Meeting Corpus",
              "ground_truth_status": "provisional_word_alignment_not_human_reviewed",
              "audio": "ES2002a.Mix-Headset.wav", "events": events}
    (cache / "ES2002a.fillers.json").write_text(json.dumps(labels, indent=2) + "\n")

    # AH1/ER0 are from the shipped English lexicon; ER1 M is an explicit pilot pronunciation.
    (cache / "fillers-en.keywords.txt").write_text("AH1 M @um\nAH1 @uh\nER0 @er\nER1 M @erm\n")
    model = cache / model_archive.name.removesuffix(".tar.bz2")
    lexicon = {}
    for line in (model / "en.phone").read_text().splitlines():
        fields = line.split()
        lexicon.setdefault(fields[0], fields[1:])
    keyword_lines = []
    for phrase in phrases:
        phones = [phone for word in phrase.upper().split() for phone in lexicon[word]]
        keyword_lines.append(" ".join(phones) + " @" + phrase.lower().replace(" ", "_"))
    (cache / "custom-en.keywords.txt").write_text("\n".join(keyword_lines) + "\n")
    labels = {**labels, "suite": "custom-en", "rules": [p.lower().replace(" ", "_") for p in phrases],
              "events": sorted(custom_events, key=lambda event: (event["start"], event["end"]))}
    (cache / "ES2002a.custom.json").write_text(json.dumps(labels, indent=2) + "\n")
    print(json.dumps({"labels": len(events), "long_events": sum(e["end"] - e["start"] >= .3 - 1e-9 for e in events),
                      "duration_seconds": duration, "acceptance_set": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/baseline"))
    prepare(parser.parse_args().cache)
