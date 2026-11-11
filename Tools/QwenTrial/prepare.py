"""Pack the frozen audio-only candidate for native deployment. No downloads or training."""
from pathlib import Path
import hashlib, importlib.util, json, struct, shutil
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'build/research'
OUT = ROOT / 'build/models/qwen-metal-trial-v1'
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
assets = BASE / 'qwen3-asr-0p6-v1/model-hf'
source = BASE / 'qwen3-asr-tail20-preflight-v1'
fit = BASE / 'qwen3-asr-new-primary-replay-v1/model.npz'
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
metadata = json.loads((BASE/'qwen3-asr-ggml-source-contract-v1/weight-metadata-mapping.json').read_text())
names = {x['HF']: x['GGUF'] for x in metadata['states']}
with safe_open(assets/'model.safetensors', framework='pt', device='cpu') as f:
    original = {k:f.get_tensor(k).float().numpy() for k in names}
fingerprint = json.loads((source/'forward.json').read_text())['body_state_sha256']
assert {k.removeprefix('model.'):hashlib.sha256(v.tobytes()).hexdigest() for k,v in original.items()} == fingerprint
packed = {names[k]:v for k,v in original.items() if not any('.self_attn.'+p+'_proj.' in k for p in 'qkv')}
for layer in range(18):
    for suffix in ['weight','bias']:
        packed[f'a.blk.{layer}.attn_qkv.{suffix}'] = np.concatenate([original[f'model.audio_tower.layers.{layer}.self_attn.{p}_proj.{suffix}'] for p in 'qkv'])
inv = torch.exp(-(np.log(10000)/447)*torch.arange(448).float())
phase = torch.arange(13)[:,None]*inv[None,:]
packed['a.position_embd.weight'] = torch.cat([phase.sin(),phase.cos()],dim=1).numpy()
assert len(packed)==230
with (OUT/'qwen-encoder.bin').open('wb') as f:
    f.write(b'HQW1'); f.write(struct.pack('<I',len(packed)))
    for name,v in packed.items():
        b=name.encode(); f.write(struct.pack('<II',len(b),v.ndim)); f.write(b)
        f.write(struct.pack('<'+'q'*v.ndim,*reversed(v.shape)))
        f.write(np.ascontiguousarray(v,dtype='<f4').tobytes())
extractor = Qwen3ASRFeatureExtractor.from_dict(json.loads((assets/'processor_config.json').read_text())['feature_extractor'])
assert extractor.n_fft==400 and extractor.hop_length==160 and extractor.dither==0
phase = 2*np.pi*np.arange(201)[:,None]*np.arange(400)[None,:]/400
with (OUT/'qwen-frontend.bin').open('wb') as f:
    for value in [torch.hann_window(400).numpy(),extractor.mel_filters.T,np.cos(phase),-np.sin(phase)]:
        f.write(np.ascontiguousarray(value,dtype='<f4').tobytes())
spec=importlib.util.spec_from_file_location('frozen_qwen_head',source/'tail_model.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
head=module.TailHead().eval().requires_grad_(False)
with np.load(fit) as state: head.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
class Action(torch.nn.Module):
    def __init__(self): super().__init__(); self.head=head
    def forward(self,x): return self.head(x)['action']
with torch.inference_mode():
    torch.onnx.export(Action(),torch.zeros(1,1024,30),OUT/'qwen-head.onnx',input_names=['features'],output_names=['logits'],dynamic_axes={'features':{2:'positions'},'logits':{1:'positions'}},opset_version=17,dynamo=False)
import onnxruntime as ort
options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
session=ort.InferenceSession(str(OUT/'qwen-head.onnx'),options,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(42);errors=[]
for width in [1,2,7,26,29,30,31]:
    x=rng.normal(size=(1,1024,width)).astype('float32')
    expected=head(torch.from_numpy(x))['action'].numpy()
    actual=session.run(None,{'features':x})[0]
    np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=1e-4)
    errors.append(float(np.max(np.abs(actual-expected))))
report={'schema':1,'model':'qwen-metal','encoder':'Qwen3-ASR-0.6B audio tower + projector (F32)','backend':'GGML Metal; CPU frontend and ONNX action head','head_source_sha256':sha(fit),'threshold':0.005040474721221557,'source_buffer_ms':100,'head_export_max_abs':max(errors),'files':{p.name:sha(p) for p in OUT.glob('*') if p.suffix in ['.bin','.onnx']},'training_updates':0,'quality_accepted':False}
(OUT/'qwen-model.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
shutil.copyfile(ROOT/'Detector/Qwen/QWEN-NOTICES.txt',OUT/'QWEN-NOTICES.txt')
print(json.dumps(report,ensure_ascii=False))
