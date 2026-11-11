"""Export an adapted action head, optionally guarded by the original head."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np
import onnxruntime as ort
import torch

ROOT=Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base-model',type=Path,required=True)
    parser.add_argument('--original-head',type=Path,required=True)
    parser.add_argument('--adapted-head',type=Path,required=True)
    parser.add_argument('--training-result',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--composition',choices=['minimum','single'],default='minimum')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    source=ROOT/'build/research/qwen3-asr-tail20-preflight-v1/tail_model.py'
    spec=importlib.util.spec_from_file_location('adapted_qwen_head',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch.set_num_threads(1)

    def load(path):
        head=module.TailHead().eval().requires_grad_(False)
        with np.load(path) as values:head.load_state_dict({k:torch.from_numpy(v) for k,v in values.items()},strict=True)
        return head

    class GuardedAction(torch.nn.Module):
        def __init__(self):
            super().__init__();self.original=load(args.original_head);self.adapted=load(args.adapted_head)
        def forward(self,features):
            old=self.original(features)['action'];new=self.adapted(features)['action']
            delta=torch.minimum(old[...,1]-old[...,0],new[...,1]-new[...,0])
            return torch.stack((torch.zeros_like(delta),delta),dim=-1)

    class SingleAction(torch.nn.Module):
        def __init__(self):
            super().__init__();self.adapted=load(args.adapted_head)
        def forward(self,features):
            return self.adapted(features)['action']

    graph=(GuardedAction() if args.composition=='minimum' else SingleAction()).eval()
    with torch.inference_mode():
        torch.onnx.export(graph,torch.zeros(1,1024,30),args.output/'qwen-head.onnx',
             input_names=['features'],output_names=['logits'],dynamic_axes={'features':{2:'positions'},'logits':{1:'positions'}},opset_version=17,dynamo=False)
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(args.output/'qwen-head.onnx'),options,providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(20261110);errors=[]
    with torch.inference_mode():
        for width in [1,2,7,26,28,29,30,31,40]:
            features=rng.normal(0,1,(1,1024,width)).astype(np.float32)
            expected=graph(torch.from_numpy(features)).numpy();actual=session.run(None,{'features':features})[0]
            np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=1e-4)
            errors.append(float(np.max(np.abs(actual-expected))))
    previous=json.loads((args.base_model/'qwen-model.json').read_text())
    assert sha(args.original_head)==previous['head_source_sha256']
    training=json.loads(args.training_result.read_text())
    assert training['completed'] and sha(args.adapted_head)==training['model_sha256']
    for name in ['qwen-encoder.bin','qwen-frontend.bin','QWEN-NOTICES.txt']:
        subprocess.run(['/bin/cp','-c',str(args.base_model/name),str(args.output/name)],check=True)
        assert sha(args.base_model/name)==sha(args.output/name)
    metadata={**previous,'head_source_sha256':sha(args.adapted_head),'original_guard_head_sha256':sha(args.original_head),
              'head_composition':'minimum(original log-odds, adapted log-odds), per cell; one shared audio encoder',
              'head_export_max_abs':max(errors),'training_updates':training['steps'],
              'training_result_sha256':sha(args.training_result),'head_trainable_parameters':143048,
              'deployed_action_head_parameters':286096,'uses_meeting_audio_at_runtime':False,
              'quality_accepted':False,'source_buffer_ms':100,
              'files':{p.name:sha(p) for p in args.output.iterdir() if p.suffix in ('.bin','.onnx')}}
    if args.composition=='single':
        metadata.pop('original_guard_head_sha256',None)
        metadata.update(head_composition='single adapted action head; no original-head veto',
                        deployed_action_head_parameters=143048)
    (args.output/'qwen-model.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
