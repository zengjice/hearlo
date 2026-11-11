"""Render gain through the same C++ DelayLine used by the audio probe."""

import ctypes
from pathlib import Path
import numpy as np

from features import HOP, SAMPLE_RATE


def load_core(path=Path("build/debug/libHearloReplayCore.dylib")):
    library = ctypes.CDLL(str(path.resolve(strict=True)))
    library.hearlo_replay_create.argtypes = [ctypes.c_uint32] * 4
    library.hearlo_replay_create.restype = ctypes.c_void_p
    library.hearlo_replay_destroy.argtypes = [ctypes.c_void_p]
    library.hearlo_replay_destroy.restype = None
    library.hearlo_replay_submit.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
    library.hearlo_replay_submit.restype = ctypes.c_int
    pointer = ctypes.POINTER(ctypes.c_float)
    library.hearlo_replay_process.argtypes = [ctypes.c_void_p, pointer, pointer, ctypes.c_uint32]
    library.hearlo_replay_process.restype = None
    return library


def decisions(probabilities, available_at, threshold, buffer_ms=100):
    result = []
    start, active = 0, False
    streak = 0
    for frame, (p, ready) in enumerate(zip(probabilities, available_at)):
        # Individual English filler class must win; mixed classes are not summed into confidence.
        winner = int(np.argmax(p))
        if winner >= 2 and p[winner] >= threshold:
            if not active:
                start = frame * HOP
                active = True
            streak += 1
            if streak >= 3:
                end = (frame + 1) * HOP
                result.append({"start": max(start, end - round(buffer_ms / 1000 * SAMPLE_RATE)),
                               "end": end, "available_at": float(ready), "gain": 10 ** (-18 / 20)})
        else:
            active = False
            streak = 0
    return result


def render_gain(frame_count, spans, library=None, delay_ms=100, sample_rate=SAMPLE_RATE):
    if sample_rate not in (16000, 48000):
        raise ValueError("Research rendering supports 16kHz or 48kHz")
    library = library or load_core()
    delay = round(sample_rate * delay_ms / 1000)
    context = library.hearlo_replay_create(sample_rate, delay, round(sample_rate * .005), round(sample_rate * .01))
    if not context:
        raise RuntimeError("C++ delay allocation failed")
    quantum = round(sample_rate * .005)  # 5ms callback quantization, independent of the model hop.
    captured = 0
    pending = 0
    output = np.empty(frame_count + delay, dtype=np.float32)
    ones = np.ones(quantum, dtype=np.float32)
    pointer = ctypes.POINTER(ctypes.c_float)
    try:
        while captured < len(output):
            now = captured / sample_rate
            while pending < len(spans) and spans[pending]["available_at"] <= now:
                span = spans[pending]
                if not library.hearlo_replay_submit(context, span["start"], span["end"], span["gain"]):
                    raise RuntimeError("Replay detection queue overflow")
                pending += 1
            count = min(quantum, len(output) - captured)
            block = output[captured:captured + count]
            library.hearlo_replay_process(context, ones.ctypes.data_as(pointer), block.ctypes.data_as(pointer), count)
            captured += count
    finally:
        library.hearlo_replay_destroy(context)
    return output[delay:delay + frame_count]


def intervals(mask):
    edges = np.diff(np.pad(mask.astype(np.int8), (1, 1)))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def assess(gain, labels, events, normal_mask, uncertain_mask=None):
    # This is signal-level overlap against weak labels, not a subjective damage judgment.
    lowered = gain <= 10 ** (-6 / 20)
    target_mask = np.repeat(labels >= 2, HOP)[:len(gain)]
    speech_mask = np.repeat(normal_mask, HOP)[:len(gain)]
    normal_damage = lowered & speech_mask
    uncertain_damage = np.zeros(len(gain), dtype=bool) if uncertain_mask is None else lowered & np.repeat(uncertain_mask, HOP)[:len(gain)]
    long_events = [event for event in events if event["end"] - event["start"] >= .3 - 1e-9]
    rows = []
    for event in long_events:
        start = max(0, round(event["start"] * SAMPLE_RATE))
        end = min(len(gain), round(event["end"] * SAMPLE_RATE))
        fraction = float(np.mean(lowered[start:end])) if end > start else 0
        left, right = max(0, start - 3200), min(len(gain), end + 3200)
        neighbor_damage = int(np.count_nonzero(normal_damage[left:right]))
        neighbor_uncertain = int(np.count_nonzero(uncertain_damage[left:right]))
        rows.append({**event, "attenuated_fraction_6db": fraction,
                     "normal_overlap_in_200ms_neighborhood_seconds": neighbor_damage / SAMPLE_RATE,
                     "uncertain_overlap_in_200ms_neighborhood_seconds": neighbor_uncertain / SAMPLE_RATE,
                     "provisional_clean_effective": fraction >= .5 and neighbor_damage == 0 and neighbor_uncertain == 0})
    damage_intervals = [(start, end) for start, end in intervals(normal_damage) if end - start >= 160]
    duration = len(gain) / SAMPLE_RATE
    evaluation_seconds = np.count_nonzero(labels != -100) * HOP / SAMPLE_RATE
    return {"duration_seconds": duration, "long_label_events": len(rows),
            "annotated_evaluation_seconds": evaluation_seconds,
            "events_with_half_attenuated": sum(row["attenuated_fraction_6db"] >= .5 for row in rows),
            "provisionally_clean_effective_events": sum(row["provisional_clean_effective"] for row in rows),
            "provisional_long_event_coverage": sum(row["provisional_clean_effective"] for row in rows) / len(rows) if rows else None,
            "normal_speech_attenuated_seconds": float(normal_damage.sum() / SAMPLE_RATE),
            "uncertain_audio_attenuated_seconds": float(uncertain_damage.sum() / SAMPLE_RATE),
            "uncertain_annotation_mask_available": uncertain_mask is not None,
            "normal_speech_overlap_runs_ge_10ms": len(damage_intervals),
            "normal_speech_overlap_runs_per_hour": len(damage_intervals) / evaluation_seconds * 3600 if evaluation_seconds else None,
            "target_seconds_attenuated": float((lowered & target_mask).sum() / SAMPLE_RATE),
            "all_seconds_attenuated": float(lowered.sum() / SAMPLE_RATE),
            "unannotated_seconds_attenuated": float((lowered & np.repeat(labels == -100, HOP)[:len(gain)]).sum() / SAMPLE_RATE),
            "subjective_damage_verified": False, "manual_labels_verified": False,
            "events": rows}
