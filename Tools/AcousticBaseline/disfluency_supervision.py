#!/usr/bin/env python3
"""Extract publisher disfluency evidence without changing training or review labels."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from dialogue_supervision import NITE, TARGETS, sha256


def parse_disfluencies(words_xml, annotations_xml, ontology, filename):
    elements = list(ET.fromstring(words_xml))
    positions = {}
    for index, element in enumerate(elements):
        identifier = element.attrib.get(NITE + 'id')
        if identifier:
            if identifier in positions:
                raise ValueError('Duplicate transcription ID')
            positions[identifier] = index
    result = []
    identifiers = set()
    for node in ET.fromstring(annotations_xml).iter('dsfl'):
        identifier = node.attrib[NITE + 'id']
        if identifier in identifiers:
            raise ValueError('Duplicate disfluency ID')
        identifiers.add(identifier)
        pointers = [p for p in node.findall(NITE + 'pointer')
                    if p.attrib.get('role') == 'dsfl-type']
        if len(pointers) != 1:
            raise ValueError('Disfluency must have exactly one type')
        match = re.fullmatch(r'dsfl-types\.xml#id\(([^)]+)\)', pointers[0].attrib['href'])
        if not match or match[1] not in ontology:
            raise ValueError('Unknown disfluency type')
        direct = []
        # Direct references only: a parent's repair type must not replace a child's hesitation.
        for child in node.findall(NITE + 'child'):
            source, fragment = child.attrib['href'].split('#', 1)
            span = re.fullmatch(r'id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?', fragment)
            if source != filename or not span:
                raise ValueError('Invalid transcription reference')
            first, last = span[1], span[2] or span[1]
            if first not in positions or last not in positions or positions[first] > positions[last]:
                raise ValueError('Unresolved or reversed transcription span')
            direct.extend(elements[positions[first]:positions[last] + 1])
        direct_ids = [element.attrib[NITE + 'id'] for element in direct]
        if len(direct_ids) != len(set(direct_ids)):
            raise ValueError('Duplicate direct reference within one disfluency')
        result.append(dict(id=identifier, kind=ontology[match[1]],
                           direct_word_ids=[e.attrib[NITE + 'id'] for e in direct
                                            if e.tag == 'w' and e.attrib.get('punc') != 'true'],
                           direct_nonword_ids=[e.attrib[NITE + 'id'] for e in direct
                                               if e.tag != 'w' or e.attrib.get('punc') == 'true'],
                           nested_annotation_ids=[e.attrib[NITE + 'id'] for e in node.findall('dsfl')]))
    return result


def usage_evidence(word, annotations):
    kinds = sorted({annotation['kind'] for annotation in annotations})
    hesitation = 'hesit' in kinds
    conflict = hesitation and (word['dialogue_type'] == 'bck' or bool({'dm', 'eet'} & set(kinds)))
    if conflict:
        use = 'conflicting_publisher_usage'
    elif hesitation and word['text'] in TARGETS and not word['truncated']:
        use = 'publisher_hesitation_default_target'
    elif word['dialogue_type'] == 'bck' or {'dm', 'eet'} & set(kinds):
        use = 'publisher_response_or_discourse_content'
    else:
        use = 'other_or_nondefault_disfluency'
    return dict(source_disfluency_types=kinds,
                source_annotation_ids=[a['id'] for a in annotations],
                usage_evidence=use, acoustic_boundary_evidence='publisher_forced_alignment',
                project_boundary_reviewed=False, audible_overlap_reviewed=False,
                training_admitted=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    for path, expected in plan['input_sha256'].items():
        if sha256(path) != expected:
            raise ValueError('Frozen input changed: ' + path)
    dataset_path, sidecar_path = Path(plan['dataset']), Path(plan['sidecars'])
    dataset, sidecars = [json.loads(p.read_text()) for p in [dataset_path, sidecar_path]]
    if [(r['session'], r['split']) for r in dataset['sessions']] != [tuple(r) for r in plan['sessions']]:
        raise ValueError('Session selection changed')
    reservation = json.loads(Path(plan['reservation']).read_text())
    forbidden = set(reservation['excluded_from_future_training_sessions'])
    if any(r['session'] in forbidden or r['split'] not in {'train', 'development'} for r in dataset['sessions']):
        raise ValueError('Selected data include reserved evaluation or unapproved split')
    by_session = {r['session']: r for r in sidecars['sessions']}
    bindings = dict(plan['input_sha256'])
    xml_bindings = {}
    records, sessions = [], []
    totals = defaultdict(Counter)
    with ZipFile(plan['annotation_archive']) as archive:
        names = set(archive.namelist())
        ontology_bytes = archive.read('ontologies/dsfl-types.xml')
        ontology = {n.attrib[NITE + 'id']: n.attrib['name']
                    for n in ET.fromstring(ontology_bytes) if NITE + 'id' in n.attrib}
        import hashlib
        xml_bindings['ontologies/dsfl-types.xml'] = hashlib.sha256(ontology_bytes).hexdigest()
        for base in dataset['sessions']:
            session, split = base['session'], base['split']
            side = by_session[session]
            words_path = sidecar_path.parent / side['words_file']
            if sha256(words_path) != side['words_sha256']:
                raise ValueError('Word sidecar changed: ' + session)
            bindings[str(words_path)] = side['words_sha256']
            words = json.loads(words_path.read_text())
            word_map = {word['id']: word for word in words}
            links, type_counts = defaultdict(list), Counter()
            available = []
            for speaker in 'ABCD':
                annotation_path = f'disfluency/{session}.{speaker}.disfluency.xml'
                if annotation_path not in names:
                    continue
                available.append(speaker)
                filename = f'{session}.{speaker}.words.xml'
                word_path = 'words/' + filename
                word_bytes, annotation_bytes = archive.read(word_path), archive.read(annotation_path)
                if hashlib.sha256(word_bytes).hexdigest() != side['source_xml_sha256'][word_path]:
                    raise ValueError('Source words differ from existing sidecar')
                xml_bindings[word_path] = hashlib.sha256(word_bytes).hexdigest()
                xml_bindings[annotation_path] = hashlib.sha256(annotation_bytes).hexdigest()
                annotations = parse_disfluencies(word_bytes, annotation_bytes, ontology, filename)
                type_counts.update(a['kind'] for a in annotations)
                for annotation in annotations:
                    for identifier in annotation['direct_word_ids']:
                        if identifier not in word_map:
                            raise ValueError('Disfluency references word absent from sidecar')
                        links[identifier].append(annotation)
            counts = Counter()
            if available:
                features_path = dataset_path.parent / base['features_file']
                mask_path = sidecar_path.parent / side['sidecar_file']
                for path, expected in [(features_path, base['features_sha256']), (mask_path, side['sidecar_sha256'])]:
                    if sha256(path) != expected:
                        raise ValueError('Base masks changed: ' + session)
                    bindings[str(path)] = expected
                with np.load(features_path) as arrays:
                    labels, normal, uncertain = arrays['labels'], arrays['normal_mask'], arrays['uncertain_mask']
                with np.load(mask_path) as arrays:
                    overlap = arrays['speaker_overlap_mask']
                for identifier, annotations in links.items():
                    if not {'hesit', 'dm', 'eet'} & {a['kind'] for a in annotations}:
                        continue
                    word = word_map[identifier]
                    evidence = usage_evidence(word, annotations)
                    record = dict(session=session, split=split, session_group=session[:-1],
                                  speakers=base['speakers'], **word, **evidence)
                    interval = word['frame_interval']
                    valid = (interval is not None and word['start'] is not None and word['end'] is not None
                             and math.isfinite(float(word['start'])) and math.isfinite(float(word['end']))
                             and float(word['end']) > float(word['start']))
                    record['valid_original_timing'] = valid
                    if valid:
                        section = slice(*interval)
                        count = interval[1] - interval[0]
                        record.update(base_positive_frames=int((labels[section] >= 2).sum()),
                                      base_normal_frames=int(normal[section].sum()),
                                      base_uncertain_frames=int(uncertain[section].sum()),
                                      annotated_overlap_frames=int(overlap[section].sum()),
                                      original_duration_seconds=float(word['end']) - float(word['start']),
                                      base_positive_fraction=float((labels[section] >= 2).sum() / count))
                    counts[evidence['usage_evidence']] += 1
                    if 'hesit' in evidence['source_disfluency_types']:
                        counts['words_with_hesitation_annotation'] += 1
                    if evidence['usage_evidence'] == 'publisher_hesitation_default_target' and valid:
                        counts['timed_default_hesitation_words'] += 1
                        if record['original_duration_seconds'] >= .3 - 1e-9:
                            counts['long_default_hesitation_words'] += 1
                            if record['base_positive_fraction'] >= .5:
                                counts['long_with_at_least_half_existing_positive_support'] += 1
                    if evidence['usage_evidence'] in {'conflicting_publisher_usage', 'publisher_response_or_discourse_content'} and valid:
                        counts['existing_positive_frames_in_usage_conflict_or_content'] += record['base_positive_frames']
                    records.append(record)
            totals[split].update(counts)
            sessions.append(dict(session=session, split=split, available_speaker_layers=available,
                                 disfluency_type_counts=dict(type_counts), counts=dict(counts)))
        license_bytes = archive.read('LICENCE.txt')
        readme_bytes = archive.read('00README_MANUAL.txt')
    if not all(sha256(path) == digest for path, digest in bindings.items()):
        raise ValueError('Input changed during extraction')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'word-evidence.jsonl').open('w') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    (args.output / 'LICENCE.txt').write_bytes(license_bytes)
    (args.output / 'SOURCE_README.txt').write_bytes(readme_bytes)
    report = dict(status='publisher_usage_evidence_not_acoustic_gold_or_training_admission',
                  plan_sha256=sha256(args.plan), source_code_sha256=sha256(__file__), input_sha256=bindings,
                  source_xml_sha256=xml_bindings, sessions=sessions, totals=dict(totals),
                  word_evidence_sha256=sha256(args.output / 'word-evidence.jsonl'),
                  reserved_evaluation_content_read=False, original_labels_changed=False,
                  training_gate=False, boundary_error_measured=False,
                  limitations=['Missing disfluency annotation is not a negative label.',
                               'Explicit hesitation is usage evidence, not a safe gain interval.',
                               'Source word times remain forced alignment, not human-reviewed boundaries.',
                               'Nested repair labels are not propagated to child words.',
                               'Source agreement alone does not establish model quality or causal label error.'])
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(output=str(args.output), records=len(records), totals=dict(totals))))


if __name__ == '__main__':
    main()
