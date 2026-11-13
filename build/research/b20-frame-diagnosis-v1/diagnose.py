"""Match replay clocks to recorded candidates before attributing missing targets."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(path.read_text())


def probabilities(queries):
    logits = queries[:, 3:].reshape(-1, 3, 2)
    return np.exp(-np.logaddexp(0, -(logits[..., 1]-logits[..., 0])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-only', action='store_true', help='Separate diagnostic limited to exactly reproduced review windows; whole-recording gate remains failed.')
    args = parser.parse_args()
    protocol = read(HERE/'protocol.json')
    trace = read(HERE/'recorded-events.json')
    replies = {e['request_id']: e for e in trace['replies']}
    threshold = protocol['threshold']
    n, start, origin = protocol['source_frames'], protocol['source_start'], protocol['analysis_source_origin']
    threshold_source = protocol['exclude_first_seconds']*48000
    package = read(ROOT/'build/review/b20-boundary-priority-v1/package.json')
    phase_reports, matching, local_matching = [], [], []
    for phase in protocol['clock_hypotheses']:
        path = HERE/'data'/f"phase-{phase['origin_mod32000']}"/'queries.csv'
        q = np.loadtxt(path, delimiter=',', ndmin=2)
        p = probabilities(q)
        offset = phase['stream_first_analysis_sample']
        ends = (q[:, 0]+offset).astype(np.int64)
        common = set(ends) & {e['analysis_end'] for e in replies.values()
                             if e['source_end']-start >= threshold_source}
        expected = {(replies[e['request_id']]['analysis_end'], e['analysis_start'], e['analysis_end'])
                    for e in trace['candidates'] if replies[e['request_id']]['analysis_end'] in common}
        actual = {(int(end), int((row[1]-2)*320+offset), int(row[1]*320+offset))
                  for row, end, probability in zip(q, ends, p.min(axis=1)) if end in common and probability >= threshold}
        report = {'phase': phase['origin_mod32000'], 'common_active_requests': len(common),
                  'expected_candidates': len(expected), 'replayed_candidates': len(actual),
                  'missing_candidates': len(expected-actual), 'extra_candidates': len(actual-expected),
                  'exact': expected == actual, 'queries_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        report['review_windows'] = []
        for segment in package['segments']:
            def in_window(key):
                return origin+3*key[1]-96-start < segment['end'] and origin+3*key[2]-96-start > segment['start']
            before = {key for key in expected if in_window(key)}
            after = {key for key in actual if in_window(key)}
            report['review_windows'].append({'id': segment['id'], 'expected': len(before), 'replayed': len(after),
                                             'exact': before == after})
        phase_reports.append(report)
        if report['exact']:
            matching.append((phase, q, p))
        if all(row['exact'] for row in report['review_windows']):
            local_matching.append((phase, q, p))
    (HERE/'phase-parity.json').write_text(json.dumps(phase_reports, indent=2)+'\n')
    print(json.dumps(phase_reports, indent=2), flush=True)
    if args.local_only:
        if len(local_matching) != 1:
            raise ValueError('No unique local match; stop local diagnostic as well.')
        phase, q, p = local_matching[0]
    elif len(matching) != 1:
        raise ValueError('No unique exact replay; stop attribution to the original runtime.')
    else:
        phase, q, p = matching[0]
    offset = phase['stream_first_analysis_sample']
    predicted = np.zeros(n, bool)
    per_cell = np.zeros(n, bool)
    for row, scores in zip(q, p):
        cell = int(row[1]); lo = origin + 3*((cell-2)*320+offset)-96-start
        hi = lo+1920
        if scores.min() >= threshold and hi > 0 and lo < n:
            predicted[max(0, lo):min(n, hi)] = True
        # Diagnostic availability only: positive cells from existing calls,
        # ignoring confirmation and original playback deadlines. Not a policy.
        for k, value in enumerate(scores):
            if value >= threshold:
                a, b = lo+k*960, lo+(k+1)*960
                if b > 0 and a < n:
                    per_cell[max(0, a):min(n, b)] = True
    manifest = read(ROOT/'datasets/2026-11-11-b20-v1/manifests/boundary-priority-v1.json')
    rows = []
    for segment, saved in manifest['saved'].items():
        for target in saved['annotations']:
            if target['label'] != 'weaken' or saved['coverage'] == 'unreviewed':
                continue
            a, b = target['start'], target['end']
            local = []
            for row, scores in zip(q, p):
                cell = int(row[1])
                lo = origin+3*((cell-2)*320+offset)-96-start
                if lo+1920 <= a or lo >= b:
                    continue
                local.append({'observed_end_sec': (origin+3*(int(row[0])+offset)-start)/48000,
                              'output_span_sec': [lo/48000, (lo+1920)/48000],
                              'probabilities': scores.tolist(), 'passed': (scores >= threshold).tolist()})
            rows.append({'segment': segment, 'target_sec': [a/48000, b/48000],
                         'confirmed_three_cell_coverage': float(predicted[a:b].mean()),
                         'any_observed_positive_cell_coverage': float(per_cell[a:b].mean()),
                         'queries_intersecting_target': len(local),
                         'rejected_by_third_only': sum(v['passed'][:2] == [True, True] and not v['passed'][2] for v in local),
                         'all_three_below': sum(not any(v['passed']) for v in local), 'queries': local})
    result = {'matched_phase': phase, 'phase_parity': phase_reports, 'threshold': threshold,
              'scope': 'Locally matching replay diagnostic; original scores were not recorded.' if args.local_only else 'Exact candidate reconstruction',
              'whole_recording_exact_gate_passed': len(matching) == 1,
              'targets': rows, 'interpretation': 'Per-cell coverage is diagnostic evidence without confirmation or playback deadlines; not proposed product quality.',
              'new_inference_passes': 2, 'trained': False, 'product_changed': False}
    (HERE/('local-diagnosis.json' if args.local_only else 'diagnosis.json')).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({**{k:v for k,v in result.items() if k not in ('targets','phase_parity')},
                      'targets': [{k:v for k,v in row.items() if k != 'queries'} for row in rows]}, indent=2))


if __name__ == '__main__':
    main()
