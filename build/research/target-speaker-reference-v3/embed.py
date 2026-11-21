"""Cache only the frozen meeting-window embeddings; source PCM stays on the research disk."""
from pathlib import Path
import sys
import numpy as np
import sherpa_onnx as sherpa
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'target-speaker-continuity-v2'))
from replay import ASSETS, CONFIG, EXTRA, RATE, STEP, embedding

def extractor():
    return sherpa.SpeakerEmbeddingExtractor(sherpa.SpeakerEmbeddingExtractorConfig(
        model=str(ASSETS/'campplus.onnx'), provider='cpu', num_threads=1))

def source(split):
    return (EXTRA if split == 'new' else ASSETS)/(CONFIG[split]['meeting']+'.wav')

if __name__ == '__main__':
    model = extractor()
    for split in ('dev','repeat','new'):
        first,last = CONFIG[split]['score']
        samples,rate = sf.read(source(split),start=first*RATE,stop=last*RATE+STEP,dtype='float32')
        assert rate==RATE and len(samples)==(last-first)*RATE+STEP
        samples=np.pad(samples,(25600,0))
        cols={}
        for name,period,width in [('short',2,12800),('long',4,25600)]:
            arr=[]
            for i in range(0,(last-first)*25,period):
                end=25600+(i+2)*STEP
                arr.append(embedding(model,samples[end-width:end]))
            cols[name]=np.stack(arr)
        np.savez(HERE/(split+'-embeddings.npz'),**cols)
        print('completed',split, flush=True)
