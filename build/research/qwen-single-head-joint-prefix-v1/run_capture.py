from pathlib import Path
import datetime
import hashlib
import json
import os
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    protocol = json.loads((HERE / 'capture-protocol.json').read_text())
    binary = ROOT / 'build/research/meeting-primary-adaptation-v1/capture'
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == protocol['capture_binary_sha256']
    assert hashlib.sha256((HERE / 'train.tsv').read_bytes()).hexdigest() == protocol['manifest_sha256']
    assert not Path(protocol['output']).exists()
    command = [str(binary), str(ROOT / protocol['model']), str(HERE / 'train.tsv'), protocol['output']]
    started = {'pid': os.getpid(), 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'command': command}
    with (HERE / 'capture-started.json').open('x') as stream: json.dump(started, stream, indent=2)
    with (HERE / 'capture.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=protocol['maximum_runtime_seconds'])
    finished = {**started, 'finished_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'exit_code': result.returncode}
    with (HERE / 'capture-completion.json').open('x') as stream: json.dump(finished, stream, indent=2)
    result.check_returncode()
    print('Native Train capture completed.', flush=True)


if __name__ == '__main__': main()
