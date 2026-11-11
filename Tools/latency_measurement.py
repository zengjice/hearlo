"""In-memory test-signal matching. This module never opens an audio device."""

import math
import numpy as np


def signal_levels(samples):
    """Return scalar PCM levels for diagnosis, without retaining the waveform."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError('Expected nonempty finite mono PCM')
    absolute = np.abs(samples)
    return {'sample_count': len(samples), 'rms': float(np.sqrt(np.mean(samples**2))),
            'peak_abs': float(absolute.max()), 'dc_mean': float(samples.mean()),
            'nonzero_samples': int(np.count_nonzero(samples)),
            'near_full_scale_samples': int(np.count_nonzero(absolute >= .999))}


class BlockTimeline:
    """Map samples using recorded hardware callback timestamps, without filling gaps."""

    def __init__(self, blocks, frame_count, sample_rate, timebase):
        if sample_rate not in (44100, 48000) or len(blocks) < 2:
            raise ValueError('Expected at least two callbacks at a supported sample rate')
        numer, denom = timebase
        if not all(isinstance(n, int) and n > 0 for n in (numer, denom, frame_count)):
            raise ValueError('Invalid host timebase or frame count')
        offsets, hosts = [], []
        end = 0
        previous_sample_end = None
        for offset, count, sample_time, host_ticks in blocks:
            if not all(isinstance(n, int) for n in (offset, count, host_ticks)):
                raise ValueError('Callback offsets, counts and host ticks must be integers')
            if offset != end or count <= 0 or host_ticks <= 0 or not math.isfinite(sample_time):
                raise ValueError('Invalid or noncontiguous callback record')
            if previous_sample_end is not None and abs(sample_time - previous_sample_end) > 1e-4:
                raise ValueError('Device sample timeline contains a gap or repeated frames')
            offsets.append(offset)
            hosts.append(host_ticks * numer // denom)
            end += count
            previous_sample_end = sample_time + count
        if end != frame_count:
            raise ValueError('Callback records do not cover exactly the captured frames')
        self.origin_ns = hosts[0]
        relative = np.array([t - self.origin_ns for t in hosts], dtype=np.float64)
        offsets = np.array(offsets, dtype=np.float64)
        steps = np.diff(relative)
        nominal = np.diff(offsets) * 1e9 / sample_rate
        if np.any(steps <= 0) or np.any(np.abs(steps - nominal) > 2e9 / sample_rate):
            raise ValueError('Host clock jumps or disagrees with sample continuity by over two frames')
        drift_ppm = ((relative[-1] / (offsets[-1] * 1e9 / sample_rate)) - 1) * 1e6
        if abs(drift_ppm) > 1000:
            raise ValueError('Device clock differs from the nominal rate by over 1000ppm')
        final_time = relative[-1] + (frame_count - offsets[-1]) * steps[-1] / np.diff(offsets)[-1]
        self.offsets = np.r_[offsets, frame_count]
        self.relative_ns = np.r_[relative, final_time]
        self.frames = frame_count
        self.sample_rate = sample_rate
        self.diagnostics = {'callbacks': len(blocks), 'frames': frame_count,
                            'drift_ppm': float(drift_ppm),
                            'maximum_callback_time_error_us': float(np.max(np.abs(steps - nominal)) / 1000)}

    def time_ns(self, frame):
        if not math.isfinite(frame) or not 0 <= frame < self.frames:
            raise ValueError('Sample is outside the recorded timeline')
        return self.origin_ns + round(float(np.interp(frame, self.offsets, self.relative_ns)))

    def frame_at_ns(self, time_ns):
        if not isinstance(time_ns, int):
            raise ValueError('Host time must be integer nanoseconds')
        relative = time_ns - self.origin_ns
        if relative < 0:
            return relative * self.offsets[1] / self.relative_ns[1]
        if relative > self.relative_ns[-1]:
            return self.frames + (relative - self.relative_ns[-1]) * (
                self.offsets[-1] - self.offsets[-2]) / (self.relative_ns[-1] - self.relative_ns[-2])
        return float(np.interp(relative, self.relative_ns, self.offsets))


def measure_recording(samples, markers, capture, source, source_start_frame):
    """Measure a complete phase from actual source and capture callback timelines."""
    if len(samples) != capture.frames or capture.sample_rate != source.sample_rate:
        raise ValueError('PCM length or device sample rates disagree with timestamps')
    ids = [item['marker_id'] for item in markers]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Markers must have unique IDs')
    rows = []
    for item in markers:
        source_ns = source.time_ns(source_start_frame + item['frame'])
        low = math.ceil(capture.frame_at_ns(source_ns - 50_000_000))
        high = math.floor(capture.frame_at_ns(source_ns + 1_000_000_000))
        result = find_marker(samples, marker(item['marker_id'], capture.sample_rate),
                             capture.sample_rate, low, high)
        result.update(marker_id=item['marker_id'], source_host_ns=source_ns)
        if result['status'] == 'ok':
            arrival_ns = capture.time_ns(result['sample_index'])
            result.update(arrival_host_ns=arrival_ns, delay_ms=(arrival_ns - source_ns) / 1e6)
            if arrival_ns < source_ns:
                result['status'] = 'negative_delay'
        rows.append(result)
    return rows


def marker(marker_id, sample_rate):
    """A distinct 64ms, -40dBFS peak marker with tapered edges and zero mean."""
    if not isinstance(marker_id, int) or not 0 <= marker_id < 65536:
        raise ValueError('Marker ID must be an integer in [0, 65536)')
    if sample_rate not in (44100, 48000):
        raise ValueError('Measurement supports 44.1kHz or 48kHz')
    count = round(.064 * sample_rate)
    chip_width = round(sample_rate / 6000)
    state = (0x9E3779B9 ^ (marker_id * 0x85EBCA6B)) & 0xFFFFFFFF
    chips = []
    for _ in range((count + chip_width - 1) // chip_width):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        chips.append(1. if state & 1 else -1.)
    carrier = np.repeat(chips, chip_width)[:count]
    envelope = .5 * (1 - np.cos(2 * np.pi * np.arange(count) / (count - 1)))
    carrier -= np.dot(carrier, envelope) / envelope.sum()
    signal = carrier * envelope
    return (signal * (.01 / np.max(np.abs(signal)))).astype(np.float32)


def find_marker(samples, reference, sample_rate, minimum_start, maximum_start):
    """Find a dominant match in an inclusive onset range; never repair bad PCM."""
    samples = np.asarray(samples, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if samples.ndim != 1 or reference.ndim != 1 or len(reference) < 2:
        raise ValueError('Expected mono PCM and a nonempty reference')
    if not np.isfinite(samples).all() or not np.isfinite(reference).all():
        raise ValueError('PCM must be finite')
    if sample_rate not in (44100, 48000) or maximum_start < minimum_start:
        raise ValueError('Invalid sample rate or onset range')
    if minimum_start < 0 or maximum_start + len(reference) > len(samples):
        return {'status': 'truncated_search'}
    centered = reference - reference.mean()
    reference_energy = np.dot(centered, centered)
    if reference_energy <= 1e-15:
        raise ValueError('Reference has no varying signal')
    segment = samples[minimum_start:maximum_start + len(reference)]
    fft_size = 1 << (len(segment) + len(reference) - 2).bit_length()
    correlation = np.fft.irfft(np.fft.rfft(segment, fft_size) *
                               np.fft.rfft(centered[::-1], fft_size), fft_size)
    correlation = correlation[len(reference) - 1:len(segment)]
    peaks = np.abs(correlation)
    index = int(peaks.argmax())
    peak = float(peaks[index])
    if peak <= 1e-12:
        return {'status': 'missing_signal'}
    sums = np.r_[0., np.cumsum(segment)]
    squares = np.r_[0., np.cumsum(segment**2)]
    length = len(reference)
    energy = (squares[index + length] - squares[index]
              - (sums[index + length] - sums[index])**2 / length)
    normalized = peak / math.sqrt(max(energy, 1e-30) * reference_energy)
    # Nearby correlation samples represent the same arrival, not a second copy.
    guard = math.ceil(.002 * sample_rate)
    competitors = peaks.copy()
    competitors[max(0, index - guard):index + guard + 1] = 0
    second = float(competitors.max(initial=0))
    ratio = peak / second if second > 0 else None
    result = {'status': 'ok', 'sample_index': minimum_start + index,
              'normalized_correlation': float(normalized), 'peak_ratio': ratio,
              'polarity': 1 if correlation[index] >= 0 else -1}
    if normalized < .6:
        result['status'] = 'low_correlation'
    elif second * 1.5 > peak:
        result['status'] = 'ambiguous_arrival'
    elif index == 0 or index == len(correlation) - 1:
        result['status'] = 'search_boundary'
    elif np.max(np.abs(segment[index:index + length])) >= .999:
        result['status'] = 'clipped_signal'
    return result


def measure_marker(samples, marker_id, sample_rate, capture_start_ns, source_start_ns,
                   minimum_delay_ms=-50, maximum_delay_ms=1000):
    """Requires continuous PCM and source/capture timestamps from one host clock."""
    if not isinstance(capture_start_ns, int) or not isinstance(source_start_ns, int):
        raise ValueError('Host timestamps must be integer nanoseconds')
    origin_ns = source_start_ns - capture_start_ns
    first = (origin_ns + round(minimum_delay_ms * 1e6)) * sample_rate
    last = (origin_ns + round(maximum_delay_ms * 1e6)) * sample_rate
    minimum_start = -(-first // 1_000_000_000)
    maximum_start = last // 1_000_000_000
    result = find_marker(samples, marker(marker_id, sample_rate), sample_rate, minimum_start, maximum_start)
    result['marker_id'] = marker_id
    if result['status'] == 'ok':
        # Subtract large clock origins as integers before converting to floating point.
        delay_ns = result['sample_index'] * 1_000_000_000 / sample_rate - origin_ns
        result['delay_ms'] = float(delay_ns / 1e6)
        if delay_ns < 0:
            result['status'] = 'negative_delay'
    return result


def summarize_pairs(expected_ids, direct, processed):
    """Keep missing/invalid markers in the denominator of a paired comparison."""
    expected_ids = list(expected_ids)
    if not expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError('Expected marker IDs must be nonempty and unique')
    lookups = []
    for rows in [direct, processed]:
        lookup = {r['marker_id']: r for r in rows}
        if len(lookup) != len(rows) or set(lookup) - set(expected_ids):
            raise ValueError('Duplicate or unexpected observed marker IDs')
        lookups.append(lookup)
    pairs = []
    for marker_id in expected_ids:
        a, b = [lookup.get(marker_id, {'status': 'missing_marker'}) for lookup in lookups]
        row = {'marker_id': marker_id, 'direct_status': a['status'], 'processed_status': b['status']}
        if a['status'] == b['status'] == 'ok':
            if not all(math.isfinite(r['delay_ms']) for r in [a, b]):
                raise ValueError('Accepted marker delay must be finite')
            row.update(direct_delay_ms=a['delay_ms'], processed_delay_ms=b['delay_ms'],
                       added_delay_ms=b['delay_ms'] - a['delay_ms'])
        pairs.append(row)
    valid = [p['added_delay_ms'] for p in pairs if 'added_delay_ms' in p]
    complete = len(valid) == len(expected_ids)
    percentiles = dict(zip(['p50', 'p95', 'p99'], map(float, np.percentile(valid, [50, 95, 99])))) if complete else None
    return {'complete': complete, 'expected_pairs': len(expected_ids), 'valid_pairs': len(valid),
            'pairs': pairs, 'added_delay_ms': percentiles,
            'percentile_method': 'linear, paired processed-minus-direct delays; only when every expected pair is valid',
            'physical_latency_verified': False}
