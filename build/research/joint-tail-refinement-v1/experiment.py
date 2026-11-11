"""One fixed offline tail-energy check against the first 20 real range reviews.

This does not edit any annotation package, browser draft, audio or feedback.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'Tools/DetectorReplay'))
import assisted_boundary_review as review
from joint_review_server import load_packages


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        assert path.read_text() == data, str(path)
    else:
        path.write_text(data)


def rms_windows(pcm, starts, width):
    return np.array([np.sqrt(np.mean(pcm[n:n+width] ** 2)) for n in starts])


def tail_proposal(pcm, bounds, next_start, config):
    """Seek the first sustained quiet patch, never return a search-cap boundary."""
    a, b = bounds
    width, hop = config['window_samples'], config['hop_samples']
    active = rms_windows(pcm, range(a, max(a+1, b-width+1), hop), width)
    context_start, context_end = max(0, a-8000), min(len(pcm), b+8000)
    local = rms_windows(pcm, range(context_start, context_end-width+1, hop), width)
    threshold = max(float(np.percentile(local, 10))*config['noise_multiplier'],
                    float(np.percentile(active, 75))*config['target_relative_amplitude'], 1/32768)
    limit = min(len(pcm)-width, b+config['max_extension_samples'])
    starts = list(range(b, limit+1, hop))
    levels = rms_windows(pcm, starts, width)
    quiet = levels <= threshold
    need = config['quiet_hops']
    end, status = b, 'no_quiet_patch_within_limit'
    for j in range(max(0, len(starts)-need+1)):
        if quiet[j:j+need].all():
            end = starts[j]
            status = 'already_quiet' if j == 0 else 'quiet_patch_found'
            break
    guarded, guard_status = end, status
    if next_start is not None:
        safe_limit = next_start-config['next_word_margin_samples']
        if end > safe_limit:
            guarded, guard_status = b, 'next_word_guard_rejects_extension'
    return {'energy_end_sample': end, 'guarded_end_sample': guarded, 'energy_status': status,
            'guarded_status': guard_status, 'rms_threshold': threshold,
            'energy_at_original_end': float(levels[0]) if len(levels) else None}


def main():
    packages, _ = load_packages(ROOT / 'build/review')
    source = ROOT / 'build/review/joint-assisted-feedback/20261025T143442-531838ab62.json'
    base_path = ROOT / 'build/review/joint-assisted-boundaries-v3/package.json'
    loaded = review.load_package(base_path, packages)
    feedback = review.validate_saved_feedback(read(source), loaded)
    assert len(feedback['updates']) == 20
    known = {(i['package_id'], i['candidate_id']): i for i in loaded['package']['items']}
    plan_path = ROOT / 'build/research/joint-assisted-boundaries-v3/protocol.json'
    plan = read(plan_path)
    jobs = {i['candidate_id']: i for i in plan['items']}
    groups = {g['id']: g for g in plan['groups']}
    config = {'sample_rate':16000,'window_samples':160,'hop_samples':80,'quiet_hops':4,
              'noise_multiplier':2.0,'target_relative_amplitude':0.12,
              'max_extension_samples':3200,'next_word_margin_samples':320}
    inputs = {str(p):review.digest(p) for p in [source, base_path, plan_path, Path(__file__)]}
    for answer in feedback['updates']:
        item = known[(answer['package_id'], answer['candidate_id'])]
        audio = ROOT / 'build/review' / item['audio_url'].removeprefix('/audio/')
        inputs[str(audio)] = review.digest(audio)
        alignment = ROOT / 'build/research/joint-assisted-boundaries-v3/alignments' / (jobs[item['candidate_id']]['group_id']+'.json')
        inputs[str(alignment)] = review.digest(alignment)
    protocol = {'config':config,'input_sha256':inputs,'source_feedback':str(source),
                'fixed_comparisons':['original','energy_only','energy_with_next_word_guard'],
                'automatic_update_gate':{'max_overshoot_beyond_primary_ms':20,'mean_absolute_error_reduction_min':0.25,
                                         'normal_word_and_overlap_validation_required':True},
                'limits':'All 20 selected examples are filler judgments. Nine overlap judgments are unknown. Primary listening boundaries are single-reviewer partitions, not independently measured exact ends. This is mechanism calibration, never independent model quality.',
                'neural_calls':0,'product_or_review_package_changes':False,'training_gate':False}
    save(HERE/'protocol.json',protocol)
    rows = []
    for answer in feedback['updates']:
        item = known[(answer['package_id'], answer['candidate_id'])]
        job = jobs[item['candidate_id']]
        group = groups[job['group_id']]
        aligned = read(ROOT/'build/research/joint-assisted-boundaries-v3/alignments'/(group['id']+'.json'))['alignment']
        next_unit = job['unit_indices'][-1]+1
        next_start = (group['utterance_clip_samples'][0]+round(aligned[next_unit]['start_time']*16000)
                      if next_unit < len(aligned) else None)
        audio = ROOT/'build/review'/item['audio_url'].removeprefix('/audio/')
        with wave.open(str(audio),'rb') as stream:
            assert stream.getparams()[:3] == (1,2,16000)
            pcm = np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.float64)/32768
        original = answer['machine_proposed_samples']
        human = answer['selected_samples']
        assert answer['verdict']=='accept' and answer['reviewed_usage']=='filler'
        proposal = tail_proposal(pcm,original,next_start,config)
        rows.append({'original_index':item['original_index'],'candidate_id':item['candidate_id'],
                     'machine_samples':original,'primary_samples':human,'overlap':answer['reviewed_overlap'],
                     'sound_identity':answer['sound_identity'],
                     'primary_end_adjustment_ms':(human[1]-original[1])/16,
                     'next_word_start_sample':next_start, 'next_word_text':aligned[next_unit]['text'] if next_start else None,
                     **proposal})
    summaries = {}
    for name, key in [('original','machine_samples'),('energy_only','energy_end_sample'),('energy_with_next_word_guard','guarded_end_sample')]:
        errors = [(r[key][1] if name=='original' else r[key])-r['primary_samples'][1] for r in rows]
        summaries[name] = {'mean_absolute_end_error_ms':statistics.mean(abs(e)/16 for e in errors),
                           'median_absolute_end_error_ms':statistics.median(abs(e)/16 for e in errors),
                           'max_overshoot_ms':max(0,max(errors))/16,
                           'overshoots_over_20ms':[r['original_index'] for r,e in zip(rows,errors) if e>320],
                           'closer_than_original':sum(abs(e)<abs(r['machine_samples'][1]-r['primary_samples'][1]) for r,e in zip(rows,errors)),
                           'farther_than_original':sum(abs(e)>abs(r['machine_samples'][1]-r['primary_samples'][1]) for r,e in zip(rows,errors)),
                           'unchanged_reference_cases_moved':[r['original_index'] for r,e in zip(rows,errors) if r['primary_end_adjustment_ms']==0 and e!=0]}
    for path,sha in inputs.items(): assert review.digest(path)==sha,path
    delta = [r['primary_end_adjustment_ms'] for r in rows]
    result = {'reviewed_items':len(rows),'remaining_unreviewed':273-len(rows),
              'ends_extended':sum(v>0 for v in delta),'ends_unchanged':delta.count(0),'ends_shortened':sum(v<0 for v in delta),
              'all_starts_unchanged':all(r['machine_samples'][0]==r['primary_samples'][0] for r in rows),
              'extension_min_ms':min(v for v in delta if v>0),'extension_median_ms':statistics.median(v for v in delta if v>0),
              'extension_max_ms':max(delta),'overlap_unknown':sum(r['overlap']=='uncertain' for r in rows),
              'sound_unknown':sum(not r['sound_identity'] for r in rows),'summaries':summaries,'rows':rows,
              'automatic_update_gate_passed':False,'normal_word_protection_validated':False,
              'neural_calls':0,'human_feedback_changed':False,'review_package_changed':False,
              'training_gate':False,'quality_accepted':False,'crosscheck_verified':False}
    save(HERE/'results.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
