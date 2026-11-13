"""Signal-only inspection: no listening labels or new processing candidates."""
import numpy as np
import soundfile as sf
import common as c


def ranges(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def main():
    manifest = c.read(c.HERE / 'full-listening.json')
    source, sr = sf.read(c.ROOT / manifest['audio']['original']['path'], dtype='float32', always_2d=True)
    audio, rate = sf.read(c.ROOT / manifest['audio']['candidate']['path'], dtype='float32', always_2d=True)
    gain = np.fromfile(c.OUT / 'candidate-gain48.f32', dtype='<f4')
    assert sr == rate == 48000 and np.array_equal(source * gain[:, None], audio)
    assert np.isfinite(audio).all() and np.isfinite(gain).all()
    assert np.all((gain >= 0) & (gain <= 1))
    delta = np.diff(gain.astype(float))
    # y[n]-y[n-1] = g[n]*(x[n]-x[n-1]) + x[n-1]*(g[n]-g[n-1]).
    modulation = np.max(np.abs(source[:-1] * delta[:, None]), axis=1)
    deep = ranges(gain <= 10**(-6/20))
    recoveries = []
    for (_, end), (start, _) in zip(deep, deep[1:]):
        if start - end > 4800:
            continue
        a, b = max(0, end - 144), min(len(gain), start + 144)
        recoveries.append({'start_sec': end / sr, 'end_sec': start / sr,
            'duration_ms': (start - end) / 48,
            'max_gain': float(gain[end:start].max()),
            'source_peak': float(np.abs(source[a:b]).max()),
            'output_peak': float(np.abs(audio[a:b]).max()),
            'modulation_step_peak': float(modulation[a:min(b, len(modulation))].max()),
            'later_half': bool(end >= len(gain) // 2)})
    # Rank by the exact gain-change contribution, separating source discontinuities.
    edges = []
    for a, b in ranges(np.abs(delta) > 1e-7):
        index = a + int(np.argmax(modulation[a:b]))
        edges.append({'start_sec': (a + 1) / sr, 'end_sec': (b + 1) / sr,
            'peak_sec': (index + 1) / sr,
            'gain_step_peak': float(np.abs(delta[a:b]).max()),
            'modulation_step_peak': float(modulation[index]),
            'output_step_peak': float(np.abs(np.diff(audio[a:b+1], axis=0)).max()),
            'later_half': bool(index >= len(gain) // 2)})
    commands = c.read(c.HERE / 'candidate-commands.json')
    late = [r for r in commands if r['source_start'] < r['played_cursor']]
    late_touching = []
    for previous, current in zip(commands, commands[1:]):
        if (previous['source_end'] == current['source_start']
                and current['played_cursor'] > current['source_start']
                and current['source_start'] >= len(gain) // 2):
            late_touching.append({'joint_sec': current['source_start'] / sr,
                'arrival_after_joint_ms': (current['played_cursor'] - current['source_start']) / 48,
                'previous_end_sec': previous['source_end'] / sr,
                'next_played_cursor_sec': current['played_cursor'] / sr})
    result = {'schema': 'hearlo-signal-artifact-inspection-v1',
        'model_sha256': manifest['model_sha256'], 'audio_sha256': manifest['audio']['candidate']['sha256'],
        'exact_source_times_gain': True, 'finite_gain_within_zero_one': True,
        'source_peak': float(np.abs(source).max()), 'output_peak': float(np.abs(audio).max()),
        'full_scale_clipped_output_samples': int((np.abs(audio) >= 1).sum()),
        'gain_step_max': float(np.abs(delta).max()),
        'smoothstep_3ms_derivative_bound': 1.5 / 144,
        'gain_steps_exceeding_bound': int((np.abs(delta) > 1.5 / 144 + 1e-6).sum()),
        'command_count': len(commands), 'start_clipped_by_play_cursor': len(late),
        'deep_intervals': len(deep), 'recoveries_at_most_100ms': recoveries,
        'later_half_edges_ranked': sorted([r for r in edges if r['later_half']], key=lambda r: -r['modulation_step_peak'])[:10],
        'later_half_touching_commands_arriving_after_joint': late_touching,
        'scope': 'Signal candidates only. Short gaps may contain normal content; amplitude metrics cannot confirm the reported audible artifact.',
        'user_location': 'Later portion, no exact timestamp',
        'audio_changed': False, 'new_training': False}
    c.save('artifact-inspection.json', result)
    print({k: v for k, v in result.items() if k not in ('recoveries_at_most_100ms', 'later_half_edges_ranked')})
    print('later short recoveries', [r for r in recoveries if r['later_half']])
    print('later largest gain-change edges', result['later_half_edges_ranked'][:5])


if __name__ == '__main__':
    main()
