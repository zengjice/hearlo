"""Simulated metrics only: never imports Core Audio or opens an audio device."""
import json
import os
from pathlib import Path
import select
import signal
import sys

fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
directory = Path(fixture["directory"])
args = sys.argv[1:]
options = dict(zip(args[1::2], args[2::2]))

if args[0] == "devices":
    print(json.dumps({"devices": [dict(uid="fixture-output", name="Fixture", default_output=True,
                                       output_channels=2, input_channels=0)]}))
    sys.exit(0)
if args[0] == "output-ready":
    print(json.dumps(dict(event="output_readiness", state="accepted", audio_started=False,
                         output_uid=options["--output"])))
    sys.exit(0)
assert args[0] == "tap"
with (directory / "workers.jsonl").open("a") as log:
    log.write(json.dumps(dict(pid=os.getpid(), owner=os.getppid())) + "\n")
frames = requests = 0
revision = 1
enabled = options["--processing-enabled"] == "1"


def emit(event, **fields):
    print(json.dumps(dict(event=event, stream_epoch=1, **fields)), flush=True)


def finish(*_):
    emit("finished", frames=frames)
    sys.exit(0)


signal.signal(signal.SIGTERM, finish)
emit("route_prepared")
emit("started")
while True:
    if os.getppid() != int(options["--owner-pid"]): finish()
    if select.select([sys.stdin], [], [], .05)[0]:
        command = sys.stdin.readline().strip()
        if not command: finish()
        if command != "ping":
            assert command in ("pause", "resume")
            enabled = command == "resume"
            revision += 1
            emit("processing_requested")
    frames += 4800
    if enabled: requests += 1
    emit("progress", frames=frames, layout_errors=0, nonzero_input_frames=frames,
         nonzero_output_frames=frames, analysis={"detector": dict(state="ready" if enabled else "disabled",
             requests=requests, applied_control_revision=revision)}, playback={"detection": {"accepted": requests}})
