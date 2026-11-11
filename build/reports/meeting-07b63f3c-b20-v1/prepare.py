"""Extract this recording without running a model or changing its PCM."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import soundfile as sf

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / 'temp/Hearlo-effect-sample-07B63F3C-b20.zip'
DATA = Path('/Volumes/Inbox/Hearlo/experiments/meeting-07b63f3c-b20-v1')
EXPECTED = 'a040df5d13c57372c4926bd96f1c60dc2bb37215b73e06cc1bcd22ca9500906e'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    assert sha(SOURCE.read_bytes()) == EXPECTED
    if not (OUT / 'data').is_symlink():
        (OUT / 'data').symlink_to(DATA, target_is_directory=True)
    assert (OUT / 'data').resolve() == DATA
    originals, processed, gains, segments = [], [], [], []
    checksum_count = frames = commands = 0
    previous_end = None
    with zipfile.ZipFile(SOURCE) as archive:
        base = 'Hearlo-effect-sample/'
        session = json.loads(archive.read(base + 'session.json'))
        for index, item in enumerate(session['segments'], 1):
            folder = base + item['directory'] + '/'
            manifest = json.loads(archive.read(folder + 'manifest.json'))
            timeline = json.loads(archive.read(folder + 'timeline.json'))
            for name, digest in manifest['sha256'].items():
                assert sha(archive.read(folder + name)) == digest, (index, name)
                checksum_count += 1
            x, rate = sf.read(io.BytesIO(archive.read(folder + 'original.wav')),
                              dtype='float32', always_2d=True)
            y, rate_y = sf.read(io.BytesIO(archive.read(folder + 'processed.wav')),
                                dtype='float32', always_2d=True)
            gain = np.frombuffer(archive.read(folder + 'gain.f32'), dtype='<f4').copy()
            assert rate == rate_y == 48000
            assert x.shape == y.shape == (len(gain), 2)
            assert len(gain) == manifest['audio_frames'] == item['audio_frames']
            assert manifest['source_end'] - manifest['source_start'] == len(gain)
            assert manifest['source_contiguous'] and not manifest['overflow']
            assert not manifest['controls'] and manifest['initial_control'] == 29
            assert str(manifest['app_build']) == '20'
            assert np.array_equal(x * gain[:, None], y)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            assert np.isin(gain, [0.0, 1.0]).all()
            if previous_end is not None:
                assert previous_end == manifest['source_start']
            previous_end = manifest['source_end']
            decisions = timeline['playback_decisions']
            assert all(d['status'] == 'accepted' and d['gain_curve'] == 'instant'
                       and d['requested_gain'] == 0 for d in decisions)
            commands += len(decisions)
            segments.append({'index': index, 'directory': item['directory'],
                             'start_sec': frames / rate,
                             'end_sec': (frames + len(gain)) / rate,
                             'frames': len(gain), 'source_start': manifest['source_start'],
                             'source_end': manifest['source_end']})
            frames += len(gain)
            originals.append(x); processed.append(y); gains.append(gain)
    assert frames == session['retained_frames'] == 5561280
    assert len(segments) == session['retained_segments'] == 7
    assert session['evicted_segments'] == 0 and session['state'] == 'ready'
    x, y, gain = np.concatenate(originals), np.concatenate(processed), np.concatenate(gains)
    hashes = {}
    for name, pcm in [('original', x), ('b20-processed', y)]:
        path = DATA / 'audio' / (name + '.wav')
        sf.write(path, pcm, 48000, subtype='FLOAT')
        actual, rate = sf.read(path, dtype='float32', always_2d=True)
        assert rate == 48000 and np.array_equal(actual, pcm)
        hashes[name] = sha(path.read_bytes())
    muted = gain == 0
    edges = np.flatnonzero(np.diff(np.r_[False, muted, False].astype(np.int8)))
    intervals = [{'start_sec': int(a) / 48000, 'end_sec': int(b) / 48000}
                 for a, b in zip(edges[::2], edges[1::2])]
    result = {
        'schema': 'hearlo-recorded-ab-audition-v1', 'session_id': session['session_id'],
        'source_zip': str(SOURCE.relative_to(ROOT)), 'source_zip_sha256': EXPECTED,
        'duration_sec': frames / 48000, 'sample_rate': 48000, 'channels': 2,
        'frames': frames, 'segments': segments, 'evicted_segments': 0,
        'payload_checksums_verified': checksum_count, 'audio_sha256': hashes,
        'actual_gain_pcm_equation_exact': True, 'concatenated_pcm_exact': True,
        'normalization': False, 'new_model_inference': False, 'accepted_commands': commands,
        'muted_sec': int(np.sum(muted)) / 48000,
        'nonzero_source_muted_sec': int(np.sum(muted & np.any(x != 0, axis=1))) / 48000,
        'muted_intervals': intervals,
        'audio_scope': 'Recorded source-aligned original/processed PCM before device resampling; not acoustic loopback.',
        'interpretation': 'Mute intervals are actual applied gain, not verified filler labels. Full length means this recording, not the entire meeting.',
        'user_feedback': {'text': '我感觉还好', 'quality_accepted': False},
    }
    (OUT / 'listen/recording.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items()
                      if k not in ('segments', 'muted_intervals')}, ensure_ascii=False, indent=2))
    print('Continuous mute intervals:', len(intervals))


if __name__ == '__main__':
    main()
