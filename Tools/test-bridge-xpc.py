#!/usr/bin/env python3
"""Build/sign isolated IPC fixtures, then run them without audio or login registration.

Requires an existing HEARLO_BUILD_APP build and an Apple Development signing identity.
Each output directory is new; failed runs and their frozen inputs are preserved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CASES = ["normal", "bad_client", "bad_server", "adhoc_client", "explicit_cancel", "late_replies",
         "backend_crash", "timeout_reentrant"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def job_status():
    result = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/com.gravtice.hearlo.bridge"], capture_output=True, text=True)
    return dict(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)


def prepare(args):
    if args.identity == "-": raise ValueError("A real team identity is required for the service")
    args.output.mkdir(parents=True)
    artifacts = []
    for scenario in CASES:
        directory = args.output / scenario
        app = directory / "XPCClient.app"
        service = app / "Contents/XPCServices/Bridge.xpc"
        for contents in [app / "Contents", service / "Contents"]:
            (contents / "MacOS").mkdir(parents=True)
            (contents / "Resources").mkdir()
        source = directory / "Source.app"
        (source / "Contents/MacOS").mkdir(parents=True)
        (source / "Contents/Info.plist").write_bytes(plistlib.dumps(dict(
            CFBundleIdentifier="com.gravtice.hearlo.tests.source", CFBundleExecutable="Source", CFBundlePackageType="APPL")))
        source_binary = source / "Contents/MacOS/Source"
        shutil.copyfile("/usr/bin/true", source_binary)
        source_binary.chmod(0o700)
        worker = app / "Contents/Resources/worker"
        worker.write_text("#!" + sys.executable + "\n" + (ROOT / "Tests/BridgeXPCWorker.py").read_text())
        worker.chmod(0o700)
        fixture = dict(directory=str(directory), worker=str(worker), source=str(source))
        for bundle in [app, service]:
            (bundle / "Contents/Resources/fixture.json").write_text(json.dumps(fixture))
        identifier = "com.gravtice.hearlo.tests.wrongclient" if scenario == "bad_client" else "com.gravtice.hearlo"
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps(dict(CFBundleIdentifier=identifier,
            CFBundleExecutable="Client", CFBundlePackageType="APPL", LSBackgroundOnly=True)))
        (service / "Contents/Info.plist").write_bytes(plistlib.dumps(dict(CFBundleIdentifier="com.gravtice.hearlo.bridge",
            CFBundleExecutable="Service", CFBundlePackageType="XPC!",
            XPCService=dict(ServiceType="Application", RunLoopType="NSRunLoop"))))
        shutil.copy2(args.build / "App/bridge-xpc-client", app / "Contents/MacOS/Client")
        shutil.copy2(args.build / "Bridge/bridge-xpc-service", service / "Contents/MacOS/Service")
        server_identifier = "com.gravtice.hearlo.tests.wrongserver" if scenario == "bad_server" else "com.gravtice.hearlo.bridge"
        subprocess.run(["codesign", "--force", "--sign", args.identity, "--timestamp=none",
                        "--identifier", server_identifier, str(service)], check=True, capture_output=True)
        subprocess.run(["codesign", "--force", "--sign", "-" if scenario == "adhoc_client" else args.identity,
                        "--timestamp=none", "--identifier", identifier, str(app)], check=True, capture_output=True)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True, capture_output=True)
        artifacts.extend(p for p in directory.rglob("*") if p.is_file())
    names = [ROOT / "CMakeLists.txt", ROOT / "App/CMakeLists.txt", ROOT / "App/BridgeClient.swift", Path(__file__).resolve()]
    names += [p for p in (ROOT / "Bridge").iterdir() if p.is_file()]
    names += [ROOT / "Tests" / name for name in ["BridgeXPCClient.swift", "BridgeXPCService.mm", "BridgeXPCWorker.py",
                                               "BridgeXPCSupport.h", "BridgeXPCSupport.mm"]]
    names += [ROOT / "Tools/AudioProbe/RouteLock.hpp", args.build / "Bridge/libHearloBridgeController.a",
              args.build / "Bridge/libHearloBridgeProtocol.a"]
    names += artifacts
    bindings = {}
    for path in names:
        name = str(path.relative_to(ROOT))
        bindings[name] = sha(path)
        frozen = args.output / "source" / name
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, frozen)
    protected = json.loads(args.protected_manifest.read_text())["protected_sha256"] if args.protected_manifest else {}
    for name, digest in protected.items(): assert sha(ROOT / name) == digest, name
    save(args.output / "preflight.json", dict(source_sha256=bindings, protected_sha256=protected,
        cases=CASES, job_before=job_status(), synthetic_audio=True, registers_login_item=False))


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def command(pid):
    return subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout.strip()


def cleanup(directory):
    service = str(directory / "XPCClient.app/Contents/XPCServices/Bridge.xpc/Contents/MacOS/Service")
    worker = str(directory / "XPCClient.app/Contents/Resources/worker")
    services = records(directory / "services.jsonl")
    workers = records(directory / "workers.jsonl")
    for entry in services:
        if command(entry["pid"]) == service:
            os.kill(entry["pid"], signal.SIGCONT)
            os.kill(entry["pid"], signal.SIGKILL)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and any(command(p["pid"]) for p in services + workers): time.sleep(.025)
    forced = []
    for entry in workers:
        if worker in command(entry["pid"]):
            os.kill(entry["pid"], signal.SIGKILL)
            forced.append(entry["pid"])
    assert not forced, ("Owned simulated worker did not exit", forced)
    assert not any(command(p["pid"]) for p in services + workers), "Owned fixture process survived cleanup"
    return dict(services=services, workers=workers, all_exited=True)


def run(args):
    plan = json.loads((args.output / "preflight.json").read_text())
    for name, digest in plan["source_sha256"].items(): assert sha(ROOT / name) == digest, name
    report = dict(status="failed", cases=[], synthetic_audio=True)
    try:
        for scenario in plan["cases"]:
            directory = args.output / scenario
            executable = directory / "XPCClient.app/Contents/MacOS/Client"
            row = dict(scenario=scenario)
            report["cases"].append(row)
            try:
                result = subprocess.run([str(executable), scenario], capture_output=True, text=True, timeout=25)
                row.update(exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
                value = json.loads(result.stdout)
                row["result"] = value
            finally:
                row["cleanup"] = cleanup(directory)
            assert result.returncode == 0 and value["status"] == "passed", (scenario, value)
            print(json.dumps(dict(scenario=scenario, status="passed")), flush=True)
        report["status"] = "passed"
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        report["job_after"] = job_status()
        report["protected_after"] = {name: sha(ROOT / name) for name in plan["protected_sha256"]}
        save(args.output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--identity")
    parser.add_argument("--protected-manifest", type=Path)
    args = parser.parse_args()
    args.build = args.build.resolve()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT): parser.error("Output must be a new directory inside the project")
    if args.mode == "prepare":
        if not args.identity: parser.error("Preparation requires --identity")
        prepare(args)
    else:
        run(args)
