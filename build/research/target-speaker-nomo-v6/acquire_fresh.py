"""Use the established V5 selection rules to prepare new room recordings."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'target-speaker-short-identity-v5'))
import acquire

EXT = acquire.replay.ASSETS.with_name(HERE.name)
GROUPS = {
    'room3': ['L_R003S02C02', 'L_R003S03C02', 'L_R003S04C02'] + [f'M_R003S{i:02}C01' for i in (1, 2, 4, 5)] + [f'S_R003S{i:02}C01' for i in range(1, 5)],
    'room4': ['L_R004S06C01'] + [f'S_R004S{i:02}C01' for i in range(1, 5)],
}


def prepare(group):
    out = HERE / group
    out.mkdir(exist_ok=True)
    acquire.EXT = EXT
    for meeting in GROUPS[group]:
        config = acquire.select(meeting, acquire.ROOT_TEST)
        if config:
            break
    else:
        raise LookupError(f'{group}: no annotated excerpt matched the selection criteria')
    print(group, config, flush=True)
    wav = EXT / (meeting + '.wav')
    end = max(config['score'][1] + 1, *(r[1] for r in config['references'].values()))
    if not wav.exists():
        acquire.holdout.root = acquire.ROOT_TEST
        acquire.holdout.meeting = meeting
        # The original encodes eight 16-bit channels at 16 kHz. This covers the prefix even near raw PCM bitrate.
        count = max(26, (end * 256000 + 1048575) // 1048576 + 1)
        with tempfile.TemporaryDirectory(dir=EXT) as tmp:
            with ThreadPoolExecutor(max_workers=8) as pool:
                chunks = list(pool.map(lambda i: acquire.holdout.get_piece(i, Path(tmp)), range(count)))
            decoded = subprocess.run(
                ['ffmpeg', '-v', 'error', '-i', 'concat:' + '|'.join(map(str, chunks)),
                 '-t', str(end), '-af', 'pan=mono|c0=c0', '-f', 's16le', 'pipe:1'],
                check=True, capture_output=True).stdout
            assert len(decoded) == end * 32000
            sf.write(wav, np.frombuffer(decoded, '<i2'), 16000, subtype='PCM_16')
    for name, path in [('wav', wav), ('rttm', Path(config['annotation']))]:
        config[name + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    replay = acquire.replay
    replay.CONFIG['new'] = config
    replay.EXTRA = EXT
    replay.HERE = out
    replay.features('new')


if __name__ == '__main__':
    prepare(sys.argv[1])
