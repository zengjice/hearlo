"""Three diagnostic excerpts, not a new full-meeting labeling task."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'build/review/b20-boundary-priority-v1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source=ROOT/'build/reports/meeting-07b63f3c-b20-v1/listen/recording.json'
    info=json.loads(source.read_text())
    clusters=[]
    for item in info['muted_intervals']:
        a,b=round(item['start_sec']*48000),round(item['end_sec']*48000)
        if clusters and a-clusters[-1]['end']<=4800:
            clusters[-1]['end']=b;clusters[-1]['pieces']+=1
        else:clusters.append({'start':a,'end':b,'pieces':1})
    selected=sorted(sorted((c for c in clusters if c['pieces']>1),key=lambda c:-(c['end']-c['start']))[:3],key=lambda c:c['start'])
    segments=[]
    for i,c in enumerate(selected,1):
        a,b=max(0,c['start']-48000),min(info['frames'],c['end']+48000)
        segments.append({'id':f'boundary-{i:02d}','start':a,'end':b,'context_start':max(0,a-48000),
                         'context_end':min(info['frames'],b+48000),
                         'annotations':[{'id':f'proposal-{i:02d}','start':c['start'],'end':c['end'],
                                         'label':'unknown','origin':'model_proposal','prior_content_confirmed':False,
                                         'note':f'由 {c["pieces"]} 个相邻静音片段合并成可编辑建议；空隙不是已确认填充音。请核起止和内容。'}]})
    audio=ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav'
    feedback=ROOT/'datasets/2026-11-11-b20-v1/boundary-feedback.json'
    package={'schema':'hearlo-continuous-annotation-package-v1','source_id':'07B63F3C',
             'source_rate':48000,'source_frames':info['frames'],'channels':2,
             'audio_file':'../../reports/meeting-07b63f3c-b20-v1/data/audio/original.wav','audio_sha256':sha(audio),
             'original_source_path':str(audio.relative_to(ROOT)),'original_source_sha256':sha(audio),
             'primary_feedback_path':str(feedback.relative_to(ROOT)),'primary_feedback_sha256':sha(feedback),
             'role':'diagnostic_boundary_reference_only','training_gate':False,'edge_uncertainty_samples':960,
             'initial_prior_content_count':0,'machine_proposal_count':3,
             'review_title':'B20 边界核对 · 只选 3 处',
             'review_intro':'这3处是相邻静音片段较多的长范围，未必就是你听到的问题。请听原声和“只听这段”，拖动金色边缘使范围完整包含呃／额且不夹正常词；把标签从“不确定”改成“弱化”或“保留”。微调后勾选已听音，选“只确认所标范围”，再保存到本机。无需重做旧标注。',
             'usage_intro':'本页仅定位边界问题，不自动训练。只选了原录音中的3处，其余声音保持未知。合并建议不是已确认的填充音，也不是新模型输出。未来如用本会议适配，不能再将它当独立验收。',
             'segments':segments,'source_proposal_sha256':sha(source)}
    package['package_sha256']=hashlib.sha256(json.dumps(package,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    path=OUT/'package.json'
    if path.exists():assert json.loads(path.read_text())==package,'Do not overwrite live review package'
    else:path.write_text(json.dumps(package,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'selected':selected,'displayed_seconds':sum(s['end']-s['start'] for s in segments)/48000,'package_sha256':package['package_sha256']},indent=2))


if __name__=='__main__':main()
