"""Causal 40 ms replay. Score files contain no reference speaker-activity labels."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import personal_vad
import sherpa_onnx as sherpa
import soundfile as sf
from ai_edge_litert.interpreter import Interpreter

HERE = Path(__file__).resolve().parent
EXT = Path('/Volumes/Inbox/Hearlo/experiments/target-speaker-audition-v1')
STEP = 640
RATE = 16000


class PersonalVad:
    def __init__(self, reference):
        self.engine = personal_vad.load_pretrained(str(EXT))
        self.interpreter = Interpreter(model_path=str(EXT / 'model_fp32.tflite'), num_threads=1)
        self.interpreter.allocate_tensors()
        self.inputs = {v['name']: v['index'] for v in self.interpreter.get_input_details()}
        self.outputs = {len(v['shape']): v['index'] for v in self.interpreter.get_output_details()}
        vector = self.engine.extract_speaker_embedding(reference)
        self.interpreter.set_tensor(self.inputs['speaker_embedding'], vector[None])
        self.state = np.zeros((1, 2, 2, 64), np.float32)
        self.chunk = np.zeros((1, 32, 40), np.float32)
        self.count = 0
        self.filterbank = self.engine._fe_v1._mel_weight_matrix.numpy()
        self.hann = np.hanning(401)[:-1].astype(np.float32)
        self.mean = self.engine.subspace['mel_mean_v1']
        self.std = self.engine.subspace['mel_std_v1']

    def features(self, data, prev):
        cfg = self.engine._fe_v1.config
        emphasized = data - cfg.preemph * np.r_[np.float32(prev), data[:-1]]
        frames = np.lib.stride_tricks.sliding_window_view(emphasized, 400)[::160]
        mel = np.abs(np.fft.rfft(frames * self.hann, n=512)).astype(np.float32) @ self.filterbank
        return (np.log(mel + cfg.log_offset) - self.mean) / self.std

    def process(self, features):
        offset = self.count % 32
        if offset == 0:
            self.chunk.fill(0)
        self.chunk[0, offset:offset + 4] = features
        self.interpreter.set_tensor(self.inputs['features'], self.chunk)
        self.interpreter.set_tensor(self.inputs['state_in'], self.state)
        self.interpreter.invoke()
        result = self.interpreter.get_tensor(self.outputs[3])[0, offset:offset + 4, 0]
        self.count += 4
        if self.count % 32 == 0:
            self.state = self.interpreter.get_tensor(self.outputs[4])
        return result


def embedding(extractor, samples):
    stream = extractor.create_stream()
    stream.accept_waveform(RATE, samples)
    stream.input_finished()
    vector = np.asarray(extractor.compute(stream))
    return vector / max(1e-10, np.linalg.norm(vector))


def run(split):
    config = json.loads((HERE / 'protocol.json').read_text())[split]
    audio, rate = sf.read(EXT / (config['id'] + '.wav'), dtype='float32')
    assert rate == RATE and audio.ndim == 1
    r0, r1 = config['reference']
    a, b = config['score']
    assert r0 >= b or r1 <= a
    reference = audio[r0*RATE:r1*RATE]
    stream = audio[a*RATE:(b+1)*RATE]
    pvad = PersonalVad(reference)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    segmentation = ort.InferenceSession(str(EXT / 'segmentation.onnx'), options, providers=['CPUExecutionProvider'])
    extractor = sherpa.SpeakerEmbeddingExtractor(sherpa.SpeakerEmbeddingExtractorConfig(
        model=str(EXT / 'campplus.onnx'), num_threads=1, provider='cpu'))
    enrolled = embedding(extractor, reference)
    # The prefix includes 1.2 s of zero history on a fresh route.
    history = 19200
    with_history = np.pad(stream, (history, 0))
    target, similarity, solo, overlap, elapsed, feature_check = [], [], [], [], [], []
    for i, start in enumerate(range(0, (b-a)*RATE, STEP)):
        cutoff = start + 2*STEP
        t0 = time.perf_counter()
        history_end = history + cutoff
        observed = with_history[history_end-history:history_end]
        classes = np.exp(segmentation.run(None, {'x': observed[None,None]})[0][0])
        centers = history-2*STEP + np.arange(4)*160 + 80
        indices = np.rint((centers - 495) / 270).astype(int)
        assert min(indices)>=0 and max(indices)<len(classes)
        probabilities = classes[indices]
        solo.extend(probabilities[:,1:4].sum(axis=1))
        overlap.extend(probabilities[:,4:7].sum(axis=1))
        t1 = time.perf_counter()
        previous = stream[start-1] if start else 0
        features = pvad.features(stream[start:start+880], previous)
        if i<40:
            feature_check.extend(features)
        target.extend(pvad.process(features))
        t2 = time.perf_counter()
        if i%2 == 0:
            similarity_score = float(embedding(extractor, observed[-12800:]) @ enrolled)
        similarity.extend([similarity_score]*4)
        t3 = time.perf_counter()
        elapsed.append([(t1-t0)*1000,(t2-t1)*1000,(t3-t2)*1000])
    check_len = len(feature_check)
    check_audio = stream[:(check_len-1)*160+400]
    expected = pvad.engine.extract_acoustic_features(check_audio)[0]
    diff = float(np.max(np.abs(np.asarray(feature_check)-expected)))
    assert diff<0.005, diff
    truth = pvad.engine.predict_features(expected, pvad.engine.extract_speaker_embedding(reference),
                                          np.zeros(check_len, np.float32))
    pdiff = float(np.max(np.abs(np.array(target[:check_len])-truth[:,0])))
    assert pdiff<0.001, pdiff
    np.savez(HERE / (split+'-scores.npz'), pvad=target, campplus=similarity, solo=solo, overlap=overlap,
             elapsed_ms=elapsed, frontend_max_error=diff, posterior_max_error=pdiff)
    print(split, 'frontend and posterior max error', diff, pdiff, 'CPU P95 ms', np.percentile(elapsed,95,axis=0),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['dev','eval'])
    run(parser.parse_args().split)
