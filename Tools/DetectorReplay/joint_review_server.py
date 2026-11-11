#!/usr/bin/env python3
"""Local listening page; keep human feedback separate from source manifests."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from urllib.parse import parse_qs, urlsplit
import uuid
import wave

from review_schema import immutable_digest
import assisted_boundary_review as assisted


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {
    "chinese-joint-supervision-v1": "中文 · 273 条",
    "ascend-joint-supervision-v1": "中英夹杂 · 47 条",
}
SCHEMA = "hearlo-joint-listening-v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_packages(root):
    packages, audio = [], {}
    for name, title in PACKAGES.items():
        directory = root / name
        source_bytes = (directory / "source.json").read_bytes()
        source = json.loads(source_bytes)
        sheet = (directory / "review.csv").read_bytes()
        rows = list(csv.DictReader(sheet.decode("utf-8-sig").splitlines()))
        if len(rows) != source["review_rows"] or immutable_digest(rows) != source["immutable_rows_sha256"]:
            raise ValueError(f"Source rows changed: {name}")
        clips = {}
        for clip in source["clips"]:
            path = (directory / clip["file"]).resolve()
            if not path.is_relative_to(directory.resolve()) or sha(path.read_bytes()) != clip["sha256"]:
                raise ValueError(f"Review audio changed: {name}/{clip['file']}")
            with wave.open(str(path)) as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (1, 2, "NONE"):
                    raise ValueError("Expected original mono PCM16")
                clips[clip["file"]] = {
                    "frames": wav.getnframes(), "sample_rate": wav.getframerate(),
                    "audio_sha256": clip["sha256"],
                    "audio_url": f"/audio/{name}/{clip['file']}",
                    "source_start_sample": clip["first_sample"],
                }
            audio[clips[clip["file"]]["audio_url"]] = path
        items = []
        for row in rows:
            info = clips[row["clip"]]
            rate = info["sample_rate"]
            if abs(float(row["clip_start"]) * rate - info["source_start_sample"]) > .01:
                raise ValueError("Original recording offset differs from sample manifest")
            if abs(float(row["clip_end"]) * rate - info["source_start_sample"] - info["frames"]) > .01:
                raise ValueError("Clip duration differs from sample manifest")
            items.append({**row, **info})
        bindings = {"review_sha256": sha(sheet), "source_sha256": sha(source_bytes)}
        packages.append({"id": name, "title": title, "items": items, **bindings,
                         "package_sha256": sha(json.dumps(bindings, sort_keys=True).encode())})
    return packages, audio


def validate_feedback(payload, packages):
    if payload.get("schema") != SCHEMA or payload.get("confirmed") is not True:
        raise ValueError("请确认反馈来自本人听音。")
    reviewer = payload.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 100:
        raise ValueError("请填写复核者代号（最多100字）。")
    records = payload.get("packages")
    if not isinstance(records, list) or not records:
        raise ValueError("没有可保存的反馈。")
    known = {p["id"]: p for p in packages}
    output, seen = [], set()
    for record in records:
        name = record.get("id")
        if name not in known or name in seen:
            raise ValueError("材料名称未知或重复。")
        seen.add(name)
        package = known[name]
        if record.get("package_sha256") != package["package_sha256"]:
            raise ValueError("材料版本已变，请保留草稿并重新打开页面。")
        items = {i["candidate_id"]: i for i in package["items"]}
        updates, ids = [], set()
        if not isinstance(record.get("updates"), list):
            raise ValueError("反馈列表格式不正确。")
        for entry in record["updates"]:
            identity = entry.get("candidate_id")
            if identity not in items or identity in ids:
                raise ValueError("条目未知或重复。")
            ids.add(identity)
            item = items[identity]
            if entry.get("listened") is not True:
                raise ValueError("未听音的条目不能提交。")
            if entry.get("usage") not in {"filler", "semantic", "backchannel", "non_target", "uncertain"}:
                raise ValueError("请选择声音用法。")
            if entry.get("overlap") not in {"yes", "no", "uncertain"}:
                raise ValueError("请选择是否有重叠说话。")
            start, end = entry.get("start_sample"), entry.get("end_sample")
            has_bounds = start is not None or end is not None
            if has_bounds and not (type(start) is int and type(end) is int and 0 <= start < end <= item["frames"]):
                raise ValueError("起止位置必须完整且在片段范围内。")
            scope = entry.get("scope", "")
            if scope not in {"", "target_sound", "semantic_word", "non_target_region", "uncertain"}:
                raise ValueError("所选范围类型不正确。")
            if has_bounds and not scope:
                raise ValueError("请说明所选范围是目标声音、整词还是普通语音。")
            sound = entry.get("sound_identity", "")
            if sound not in {"", "e", "en", "um", "uh", "er", "erm", "other", "uncertain"}:
                raise ValueError("声音类别不正确。")
            notes = entry.get("notes", "")
            if not isinstance(notes, str) or len(notes) > 4000:
                raise ValueError("备注最多4000字。")
            source_start = item["source_start_sample"]
            updates.append({"candidate_id": identity, "usage": entry["usage"], "overlap": entry["overlap"],
                            "listened": True, "sound_identity": sound, "scope": scope,
                            "selected_samples": [start, end] if has_bounds else None,
                            "source_samples": [source_start + start, source_start + end] if has_bounds else None,
                            "source_seconds": [(source_start + start) / item["sample_rate"],
                                               (source_start + end) / item["sample_rate"]] if has_bounds else None,
                            "sample_rate": item["sample_rate"], "audio_sha256": item["audio_sha256"],
                            "status": "needs_review" if entry["usage"] == "uncertain" or entry["overlap"] == "uncertain"
                            else "primary_listening_with_interval" if has_bounds else "needs_boundary",
                            "notes": notes.strip()})
        if updates:
            output.append({"id": name, "package_sha256": package["package_sha256"],
                           "review_sha256": package["review_sha256"], "source_sha256": package["source_sha256"],
                           "updates": updates})
    if not output:
        raise ValueError("没有可保存的反馈。")
    return {"schema": SCHEMA, "reviewer": reviewer.strip(), "recorded_at": datetime.now(timezone.utc).isoformat(),
            "confirmation_method": "Reviewer confirms listening to each submitted original clip",
            "packages": output, "crosscheck_verified": False, "training_gate": False, "quality_accepted": False}


def save_feedback(result, destination):
    destination.mkdir(parents=True, exist_ok=True)
    name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:10] + ".json"
    path = destination / name
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return name


def make_server(root, destination, port):
    packages, audio = load_packages(root)
    assets = Path(__file__).with_name("joint_review")
    assisted_packages = {}
    for path in root.glob('joint-assisted-boundaries-v*/package.json'):
        match = re.fullmatch(r'joint-assisted-boundaries-v([0-9]+)', path.parent.name)
        if match:
            assisted_packages[path.parent.name] = assisted.load_package(path, packages)
    default_batch = max(assisted_packages, key=lambda name: int(name.rsplit('v', 1)[1]), default=None)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, mime="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}

        def do_GET(self):
            if not self.valid_host():
                return self.respond(403, {"error": "只接受本机地址。"})
            path = urlsplit(self.path).path
            batch = parse_qs(urlsplit(self.path).query).get('batch', [default_batch])[0]
            assisted_package = assisted_packages.get(batch)
            if path == "/api/packages":
                return self.respond(200, {"packages": packages})
            if path == '/api/assisted-package' and assisted_package is not None:
                try:
                    body = assisted.public_package(assisted_package)
                    versions = [assisted_package]
                    previous_sha = assisted_package['package'].get('previous_package_sha256')
                    while previous_sha:
                        previous = next((p for p in assisted_packages.values() if p['package_sha256'] == previous_sha), None)
                        if previous is None or previous in versions:
                            raise ValueError('初标版本来源缺失或循环，请保留草稿。')
                        versions.insert(0, previous)
                        previous_sha = previous['package'].get('previous_package_sha256')
                    body['saved_answers'] = {}
                    for version in versions:
                        for key, row in assisted.saved_progress(version, destination.parent / 'joint-assisted-feedback').items():
                            prior = body['saved_answers'].get(key)
                            if prior is None or datetime.fromisoformat(row['recorded_at']) >= datetime.fromisoformat(prior['recorded_at']):
                                body['saved_answers'][key] = row
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    return self.respond(409, {'error': str(exc)})
                return self.respond(200, body)
            if path in {'/assisted', '/assisted.js'} and assisted_package is not None:
                filename = ('assisted.js' if path.endswith('.js') else
                            'assisted_full.html' if assisted_package['package'].get('full_review') else 'assisted.html')
                mime = 'text/javascript; charset=utf-8' if filename.endswith('.js') else 'text/html; charset=utf-8'
                return self.respond(200, (assets / filename).read_bytes(), mime)
            if path in {'/assisted_full.js', '/assisted_state.js'} and assisted_package is not None:
                return self.respond(200, (assets / path[1:]).read_bytes(), 'text/javascript; charset=utf-8')
            if path in {"/", "/index.html", "/app.js"}:
                filename = "app.js" if path == "/app.js" else "index.html"
                mime = "text/javascript; charset=utf-8" if filename.endswith("js") else "text/html; charset=utf-8"
                return self.respond(200, (assets / filename).read_bytes(), mime)
            if path in audio:
                return self.respond(200, audio[path].read_bytes(), "audio/wav")
            self.respond(404, {"error": "未找到。"})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.valid_host() or origin != "http://" + self.headers.get("Host", "") or self.headers.get("X-Hearlo-Review") != "1":
                return self.respond(403, {"error": "请从本机复核页保存。"})
            is_assisted = self.path == '/api/assisted-feedback' and bool(assisted_packages)
            if self.path != "/api/feedback" and not is_assisted:
                return self.respond(404, {"error": "未找到。"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024 * 1024:
                    raise ValueError("反馈大小不正确。")
                payload = json.loads(self.rfile.read(size))
                assisted_package = None
                if is_assisted:
                    assisted_package = next((p for p in assisted_packages.values() if p['package_sha256'] == payload.get('package_sha256')), None)
                    if assisted_package is None:
                        raise ValueError('初标版本未知，请先保留草稿。')
                result = assisted.validate_feedback(payload, assisted_package) if is_assisted else validate_feedback(payload, packages)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                return self.respond(400, {"error": str(exc)})
            try:
                folder = destination.parent / 'joint-assisted-feedback' if is_assisted else destination
                name = save_feedback(result, folder)
            except OSError:
                return self.respond(500, {"error": "写入本机失败，草稿仍保留。请下载JSON备份。"})
            count = len(result['updates']) if is_assisted else sum(len(p['updates']) for p in result['packages'])
            self.respond(201, {"file": name, "count": count, "feedback": result})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "build/review")
    parser.add_argument("--feedback-dir", type=Path, default=ROOT / "build/review/joint-feedback")
    parser.add_argument("--port", type=int, default=57119)
    args = parser.parse_args()
    server = make_server(args.root, args.feedback_dir, args.port)
    print(f"Review page: http://127.0.0.1:{server.server_port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
