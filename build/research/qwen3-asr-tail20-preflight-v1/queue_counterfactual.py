"""Explain the failed FIFO probe without new model calls or altered verdicts."""
import numpy as np
import probe as p
import contract as c
import reference as math
import sys
sys.path.insert(0, str(p.ROOT / 'Tools/AcousticBaseline'))
from joint_action_policy import ActionPolicy


def latest_only(rows):
    by_end = {row['end']: row for row in rows}
    maximum = max(by_end); next_end = 1280; now = 0.; result = []
    while next_end <= maximum:
        now = max(now, next_end / 16000)
        end = max(next_end, min(maximum, int(np.floor(now / .08)) * 1280))
        finish = now + by_end[end]['compute_seconds']
        result.append({'end': end, 'start': now, 'available_at': finish, 'compute_seconds': by_end[end]['compute_seconds']})
        now, next_end = finish, end + 1280
    return result


def main():
    assert p.read(p.HERE / 'verification.json')['passed']
    assert p.read(p.HERE / 'execution.json')['f0_screen_passed'] is False
    forward, plan = p.read(p.HERE / 'forward.json'), p.read(p.HERE / 'protocol.json')
    files = [p.HERE / name for name in ('queue_counterfactual.py', 'forward.json', 'protocol.json', 'execution.json', 'verification.json', 'cost-attribution.json')]
    bindings = {str(file): p.sha(file) for file in files}
    p.save(p.HERE / 'queue-counterfactual-protocol.json', {'source_sha256': bindings,
        'scope': 'Post-failure explanation only. Reuse each actual prefixcompute duration. Simulate capacity1latest-only mailbox withallunstartedoutdatedrequestsdiscarded,zero outsidecomputeoverhead;alltargetandlossdenominatorsretained. Compute may changeunderactualdifferentpacing,sothis is not a newtimingmeasurementorpass. No new model/head calls or training.',
        'new_model_calls': 0, 'optimizer_updates': 0})
    gold = p.read(p.BASE / 'chinese-hubert-usage-head-quality-v1/dataset.json')
    summaries, ages, outputs = [], [], []
    for job in plan['stream_jobs']:
        actual = forward['stream'][job['id']]; trace = latest_only(actual)
        ages.extend(row['available_at'] - (row['end'] - 320) / 16000 for row in trace)
        original = gold['jobs'][job['gold_job']]
        targets = [r['selected_samples'] for r in job['long_targets']]
        keep = [(a, b) for a, b, k in original['source_action_spans'] if k == 0]
        policy = ActionPolicy(.995); commands = []
        for row in trace:
            cells = c.cells(row['end']); allowed = [c.positive_bin(v['cell_start'], v['cell_end'], targets, keep) for v in cells]
            binary = np.array([[not value, value] for value in allowed], np.float64)
            commands.extend(policy.push(cells, binary, row['available_at']))
        gain = math.independent_gain(job['samples'], commands)
        score = p.score(gain, original)
        outputs.extend(r for r in score['targets'] if r['long'])
        summaries.append({'job': job['id'], 'original_requests': len(actual), 'simulated_requests': len(trace),
            'unstarted_requests_dropped': len(actual) - len(trace), 'trace': trace, 'score': score})
    assert len(outputs) == 4
    result = {'scope': 'Analytic optimistic scheduler simulation; not a measured latest-only execution or model quality. FIFO result remains failed.',
        'jobs': summaries, 'simulated_processed_newest_age_p50_p95_max_ms': list(map(float, np.percentile(ages, (50, 95, 100)) * 1000)),
        'processed_requests': len(ages), 'discarded_requests': 267 - len(ages),
        'oracle_long_clean_effective': sum(r['clean_effective'] for r in outputs), 'longs': outputs,
        'new_model_calls': 0, 'optimizer_updates': 0, 'quality_accepted': False,
        'source_sha256': bindings}
    p.save(p.HERE / 'queue-counterfactual.json', result)
    print({key: result[key] for key in ('processed_requests', 'discarded_requests', 'simulated_processed_newest_age_p50_p95_max_ms', 'oracle_long_clean_effective', 'new_model_calls')}, flush=True)


if __name__ == '__main__':
    main()
