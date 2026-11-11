#!/usr/bin/env python3
"""Import AMI dialogue-function sidecars without changing acoustic targets or evaluation."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

NITE = '{http://nite.sourceforge.net/}'
TARGETS = {'um', 'uh', 'er', 'erm'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def map_word_acts(words_xml, acts_xml, ontology, filename):
    elements = list(ET.fromstring(words_xml))
    positions = {}
    for index, element in enumerate(elements):
        identifier = element.attrib.get(NITE + 'id')
        if identifier:
            if identifier in positions:
                raise ValueError('Duplicate transcription ID')
            positions[identifier] = index
    assigned = {}
    for act in ET.fromstring(acts_xml):
        pointers = [p for p in act.findall(NITE + 'pointer') if p.attrib.get('role') == 'da-aspect']
        if len(pointers) > 1:
            raise ValueError('Dialogue act has multiple da-aspect pointers')
        kind = None
        if pointers:
            match = re.fullmatch(r'da-types\.xml#id\(([^)]+)\)', pointers[0].attrib['href'])
            if not match or match[1] not in ontology:
                raise ValueError('Unknown dialogue-act type')
            kind = ontology[match[1]]
        children = act.findall(NITE + 'child')
        if not children:
            raise ValueError('Dialogue act has no referenced transcription')
        for child in children:
            source, fragment = child.attrib['href'].split('#', 1)
            if source != filename:
                raise ValueError('Dialogue span references another transcription file')
            span = re.fullmatch(r'id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?', fragment)
            if not span or span[1] not in positions or (span[2] or span[1]) not in positions:
                raise ValueError('Unresolved dialogue word span')
            start, end = positions[span[1]], positions[span[2] or span[1]]
            if start > end:
                raise ValueError('Reversed dialogue word span')
            for element in elements[start:end + 1]:
                if element.tag != 'w' or element.attrib.get('punc') == 'true':
                    continue
                identifier = element.attrib[NITE + 'id']
                if identifier in assigned:
                    raise ValueError('Word assigned to more than one dialogue act')
                assigned[identifier] = (kind, act.attrib[NITE + 'id'])
    result = []
    for element in elements:
        if element.tag != 'w' or element.attrib.get('punc') == 'true':
            continue
        identifier = element.attrib[NITE + 'id']
        kind, act_id = assigned.get(identifier, (None, None))
        result.append({'id': identifier, 'text': (element.text or '').strip().lower(),
                       'start': element.attrib.get('starttime'), 'end': element.attrib.get('endtime'),
                       'truncated': element.attrib.get('trunc') == 'true', 'dialogue_type': kind,
                       'dialogue_act_id': act_id})
    return result


def make_masks(words, labels, normal, uncertain):
    count = len(labels)
    if normal.shape != labels.shape or uncertain.shape != labels.shape or labels.ndim != 1:
        raise ValueError('Base frame arrays must share one time grid')
    activity = np.zeros((4, count), dtype=bool)
    backchannel = np.zeros(count, dtype=bool)
    other_word = np.zeros(count, dtype=bool)
    for word in words:
        word['frame_interval'] = None
        if word['start'] is None or word['end'] is None:
            word['timing_status'] = 'untimed'
            continue
        start, end = float(word['start']), float(word['end'])
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError('Invalid word timing: ' + word['id'])
        if end == start or not any(c.isalnum() for c in word['text']):
            word['timing_status'] = 'zero_duration_or_nonlexical'
            continue
        a, b = max(0, int(start * 100)), min(count, math.ceil(end * 100))
        if a >= b:
            raise ValueError('Word lies outside the base audio grid')
        word['frame_interval'] = [a, b]
        word['timing_status'] = 'original_word_alignment_unreviewed'
        activity['ABCD'.index(word['speaker']), a:b] = True
        if word['dialogue_type'] == 'bck' and not word['truncated']:
            backchannel[a:b] = True
        else:
            other_word[a:b] = True
    overlap = activity.sum(axis=0) > 1
    eligible = backchannel & ~other_word & ~overlap & normal & ~uncertain & (labels == 0)
    conflict = backchannel & (labels >= 2)
    for word in words:
        interval = word['frame_interval']
        is_backchannel = word['dialogue_type'] == 'bck' and not word['truncated']
        word['eligible_backchannel_frames'] = int(eligible[slice(*interval)].sum()) if interval and is_backchannel else 0
    return {'backchannel_word_mask': backchannel, 'eligible_backchannel_mask': eligible,
            'backchannel_filler_conflict_mask': conflict, 'other_dialogue_word_mask': other_word,
            'speaker_overlap_mask': overlap}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    base_path = Path(plan['base_dataset'])
    if sha256(base_path) != plan['base_dataset_sha256'] or sha256(plan['annotation_archive']) != plan['annotation_sha256']:
        raise ValueError('Frozen source digest mismatch')
    dataset = json.loads(base_path.read_text())
    planned = [(r['session'], r['split'], r['features_sha256']) for r in plan['sessions']]
    actual = [(r['session'], r['split'], r['features_sha256']) for r in dataset['sessions']]
    if actual != planned or any(r['split'] in plan['excluded_splits'] for r in dataset['sessions']):
        raise ValueError('Dataset split or source set differs from the frozen plan')
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'schema_version': 1, 'base_dataset': str(base_path), 'base_dataset_sha256': sha256(base_path),
              'plan_sha256': sha256(args.plan), 'source_code_sha256': sha256(__file__),
              'license': 'CC-BY-4.0', 'attribution': 'AMI Consortium, AMI Meeting Corpus',
              'status': 'dialogue_function_sidecars_with_unreviewed_word_alignment',
              'original_targets_changed': False, 'evaluation_changed': False, 'sessions': []}
    with ZipFile(plan['annotation_archive']) as archive:
        ontology = {node.attrib[NITE + 'id']: node.attrib['name']
                    for node in ET.fromstring(archive.read('ontologies/da-types.xml')).iter()
                    if not len(node) and NITE + 'id' in node.attrib}
        (args.output / 'LICENCE.txt').write_bytes(archive.read('LICENCE.txt'))
        for row in dataset['sessions']:
            session = row['session']
            base_file = base_path.parent / row['features_file']
            if sha256(base_file) != row['features_sha256']:
                raise ValueError('Base array digest mismatch: ' + session)
            words, sources = [], {}
            for speaker in 'ABCD':
                filename = f'{session}.{speaker}.words.xml'
                source_paths = [f'words/{filename}', f'dialogueActs/{session}.{speaker}.dialog-act.xml']
                contents = [archive.read(p) for p in source_paths]
                sources.update({p: hashlib.sha256(b).hexdigest() for p, b in zip(source_paths, contents)})
                words += [dict(w, speaker=speaker) for w in map_word_acts(*contents, ontology, filename)]
            with np.load(base_file) as data:
                labels = data['labels']
                masks = make_masks(words, labels, data['normal_mask'], data['uncertain_mask'])
            npz = args.output / (session + '.npz')
            word_file = args.output / (session + '.words.json')
            np.savez_compressed(npz, **masks)
            word_file.write_text(json.dumps(words, indent=2) + '\n')
            summary = {'session': session, 'split': row['split'], 'speakers': row['speakers'],
                       'base_features_sha256': row['features_sha256'], 'source_xml_sha256': sources,
                       'sidecar_file': npz.name, 'sidecar_sha256': sha256(npz),
                       'words_file': word_file.name, 'words_sha256': sha256(word_file),
                       'word_count': len(words), 'unmapped_words': sum(w['dialogue_type'] is None for w in words),
                       'untyped_dialogue_acts': sorted({w['dialogue_act_id'] for w in words
                                                       if w['dialogue_act_id'] and w['dialogue_type'] is None}),
                       'dialogue_word_counts': dict(Counter(w['dialogue_type'] or 'unmapped' for w in words)),
                       'backchannel_words': sum(w['dialogue_type'] == 'bck' for w in words),
                       'eligible_backchannel_words': sum(w['eligible_backchannel_frames'] > 0 for w in words),
                       'backchannel_target_words': sum(w['dialogue_type'] == 'bck' and w['text'] in TARGETS for w in words),
                       'frame_counts': {name: int(mask.sum()) for name, mask in masks.items()}}
            result['sessions'].append(summary)
            print(json.dumps({k: summary[k] for k in ['session', 'split', 'backchannel_words',
                                                     'eligible_backchannel_words', 'backchannel_target_words', 'frame_counts']}), flush=True)
    (args.output / 'dataset.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
