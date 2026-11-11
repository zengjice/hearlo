"""Scalar recording diagnostics, separate from delay acceptance and device I/O."""
import math

import numpy as np

import latency_measurement as meter


BANDS = ((0, 300), (300, 1000), (1000, 3400), (3400, None))


def _bandpass(rate):
    n = np.arange(257) - 128
    low, high = np.array((1000, 6000)) / rate
    h = (2 * high * np.sinc(2 * high * n) - 2 * low * np.sinc(2 * low * n)) * np.hanning(len(n))
    h /= abs(np.sum(h * np.exp(-2j * np.pi * 3500 / rate * np.arange(len(h)))))
    return h


def _band_match_summary(samples, filtered, reference, rate, low, high, h):
    support = len(h) - 1
    if low < support or high + len(reference) + support > len(samples):
        result = {'status': 'truncated_search'}
    else:
        template = np.convolve(reference, h, mode='full')
        result = meter.find_marker(filtered, template, rate, low - support, high - support)
        if result['status'] == 'ok':
            start = result['sample_index'] + support
            if np.max(np.abs(samples[start:start + len(reference)])) >= .999:
                result['status'] = 'clipped_signal'
    # Filtered matches are diagnostic evidence, never another accepted arrival time.
    return {key: result.get(key) for key in ('status', 'normalized_correlation', 'peak_ratio', 'polarity')}


def window_levels(samples, rate, first, last):
    """Report a complete half-open window; never clamp missing input."""
    result = {'first_frame': first, 'end_frame': last}
    if first < 0 or last > len(samples) or last - first < 3:
        return dict(result, status='unavailable_window')
    segment = np.asarray(samples[first:last], dtype=np.float64)
    levels = meter.signal_levels(segment)
    ac = segment - segment.mean()
    taper = np.hanning(len(ac))
    spectrum = np.abs(np.fft.rfft(ac * taper)) ** 2
    spectrum[1:-1 if len(ac) % 2 == 0 else None] *= 2
    spectrum /= len(ac) * np.dot(taper, taper)
    frequencies = np.fft.rfftfreq(len(ac), 1 / rate)
    band_rms = []
    for low, high in BANDS:
        selected = frequencies >= low
        if high is not None:
            selected &= frequencies < high
        band_rms.append(float(np.sqrt(spectrum[selected].sum())))
    length = round(.064 * rate)
    maximum = None
    if len(ac) >= length:
        sums = np.r_[0., np.cumsum(ac)]
        squares = np.r_[0., np.cumsum(ac ** 2)]
        means = (sums[length:] - sums[:-length]) / length
        variances = (squares[length:] - squares[:-length]) / length - means ** 2
        maximum = float(np.sqrt(max(0., float(variances.max()))))
    return dict(result, status='ok', levels=levels, ac_rms=float(np.sqrt(np.mean(ac ** 2))),
                band_rms=band_rms, max_marker_window_ac_rms=maximum)


def recording_diagnostics(samples, measurements, capture):
    """Use source hardware times already established by the original matcher."""
    samples = np.asarray(samples)
    if (samples.ndim != 1 or len(samples) != capture.frames or not np.isfinite(samples).all()
            or not measurements):
        raise ValueError('Diagnostics require complete finite mono PCM and marker measurements')
    rate = capture.sample_rate

    def window(first_ns, last_ns):
        return window_levels(samples, rate, math.ceil(capture.frame_at_ns(first_ns)),
                             math.ceil(capture.frame_at_ns(last_ns)))

    first_source_ns = min(row['source_host_ns'] for row in measurements)
    background = window(first_source_ns - 750_000_000, first_source_ns - 250_000_000)
    h = _bandpass(rate)
    filtered = np.convolve(samples, h, mode='valid')
    rows = []
    for measured in measurements:
        source_ns = measured['source_host_ns']
        reference_frames = len(meter.marker(measured['marker_id'], rate))
        arrival = window(source_ns - 50_000_000,
                         source_ns + 1_000_000_000 + math.ceil(reference_frames * 1e9 / rate))
        wrong_id = measured['marker_id'] ^ 32768
        control = meter.find_marker(samples, meter.marker(wrong_id, rate), rate,
                                    math.ceil(capture.frame_at_ns(source_ns - 50_000_000)),
                                    math.floor(capture.frame_at_ns(source_ns + 1_000_000_000)))
        correct_ncc = measured.get('normalized_correlation')
        control_ncc = control.get('normalized_correlation')
        low = math.ceil(capture.frame_at_ns(source_ns - 50_000_000))
        high = math.floor(capture.frame_at_ns(source_ns + 1_000_000_000))
        band_correct = _band_match_summary(samples, filtered, meter.marker(measured['marker_id'], rate),
                                           rate, low, high, h)
        band_control = _band_match_summary(samples, filtered, meter.marker(wrong_id, rate),
                                           rate, low, high, h)
        a, b = band_correct['normalized_correlation'], band_control['normalized_correlation']
        ratio = None
        if background['status'] == arrival['status'] == 'ok' and background['ac_rms'] > 0:
            ratio = arrival['ac_rms'] / background['ac_rms']
        rows.append({'marker_id': measured['marker_id'], 'arrival_window': arrival,
                     'window_to_background_ac_rms_ratio': ratio,
                     'correct_marker_status': measured['status'],
                     'correct_marker_ncc': correct_ncc,
                     'control_marker_id': wrong_id, 'control_marker_status': control['status'],
                     'control_marker_ncc': control_ncc,
                     'correct_minus_control_ncc': correct_ncc - control_ncc
                     if correct_ncc is not None and control_ncc is not None else None,
                     'bandpass': {'correct': band_correct, 'control': band_control,
                                  'correct_minus_control_ncc': a - b if a is not None and b is not None else None}})
    return {'schema': 1, 'diagnostic_only': True, 'background': background,
            'bands_hz': [[low, high if high is not None else rate / 2] for low, high in BANDS],
            'bandpass': {'band_hz': [1000, 6000], 'taps': 257, 'window': 'Hann', 'timing_qualified': False},
            'markers': rows}
