from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
source=ROOT/'build/research/qwen3-asr-bounded-prefix-quality-v1/Dev-data.json'
rows=json.loads(source.read_text())['rows']
pcm_dir=HERE/'dev-pcm';pcm_dir.mkdir(exist_ok=False)
manifest=[];sources={}
for row in rows:
    meta=row['PCM_meta'];path=Path(meta['PCM_file'])
    with np.load(path) as z:pcm=z['quantized_PCM'].astype('<i4')
    assert len(pcm)==row['job']['samples']
    assert hashlib.sha256(pcm.tobytes()).hexdigest()==meta['PCM_sha256']
    key='dev-'+str(row['id']);output=pcm_dir/(key+'.f32')
    (pcm.astype(np.float32)/np.float32(32768)).astype('<f4').tofile(output)
    manifest.append(f'{key}\tanalysis16\t{output}\n')
    sources[key]={'job':row['job'],'pcm_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'source':str(path.relative_to(ROOT))}
(HERE/'dev.tsv').write_text(''.join(manifest))
(HERE/'dev-sources.json').write_text(json.dumps({'source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'rows':sources,
 'purpose':'Previously exposed Dev only for precommitted regression. Immutable analysis PCM matches native port convention; no mutable interpolation-tail correction.',
 'training_labels_used':False},ensure_ascii=False,indent=2)+'\n')
print('Prepared 50 regression streams; no Dev labels used for fitting.')
