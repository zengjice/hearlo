"""Infer clock hypotheses from recorded scheduling, then instrument an unchanged detector copy."""
from pathlib import Path
import collections
import hashlib
import json
import subprocess
import zipfile

import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILD = Path('/Volumes/Inbox/Hearlo/build/gravtice-instant-mute-b20')
MODEL = BUILD / 'Hearlo.app/Contents/Helpers/HearloAudioProbe.app/Contents/XPCServices/HearloDetector.xpc/Contents/Resources'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ready(cell):
    owners = {}
    for p in range(26):
        center = p//13*16000 + p%13*1280
        for slot in range(4):
            a = center-640+slot*320
            if a >= 0 and a+320 <= 32000:
                owners.setdefault(a//320, p)
    p = owners[cell % 100]
    center = p//13*16000+p%13*1280
    return cell//100*32000 + ((max((cell%100+1)*320, center+1)+319)//320)*320


def main():
    if (HERE/'protocol.json').exists():
        raise ValueError('Prepared already; preserve the frozen protocol.')
    info = json.loads((ROOT/'build/reports/meeting-07b63f3c-b20-v1/listen/recording.json').read_text())
    events, commands = [], []
    source_zip = ROOT/info['source_zip']
    assert sha(source_zip) == info['source_zip_sha256']
    with zipfile.ZipFile(source_zip) as z:
        for segment in info['segments']:
            timeline = json.loads(z.read('Hearlo-effect-sample/'+segment['directory']+'/timeline.json'))
            events.extend(timeline['model_events']); commands.extend(timeline['playback_decisions'])
    replies = {e['request_id']: e for e in events if e['kind'] == 'reply'}
    candidates = [e for e in events if e['kind'] == 'candidate']
    assert {(e['epoch'], e['generation'], e['revision']) for e in replies.values()} == {(1, 36, 1)}
    source_origins = {e['source_start']-3*e['analysis_start']+96 for e in replies.values()}
    assert len(source_origins) == 1
    analysis_source_origin = source_origins.pop()
    phase_options = []
    for offset in range(candidates[0]['analysis_start'] % 320, 32000, 320):
        if all(max(ready(k) for k in range((e['analysis_start']-offset)//320, (e['analysis_start']-offset)//320+3))+offset
               == replies[e['request_id']]['analysis_end'] for e in candidates):
            phase_options.append(offset)
    assert phase_options == [15595, 31595]
    source_start = info['segments'][0]['source_start']
    analysis_first, leading = divmod(source_start-analysis_source_origin, 3)
    phases = [{'origin_mod32000': p, 'prefix_zeros16': (analysis_first-p) % 32000,
               'stream_first_analysis_sample': analysis_first-(analysis_first-p) % 32000} for p in phase_options]
    assert sha(MODEL/'qwen-head.onnx') == '68380223b4682f211a5d279763b800f48e8e598f5df121398c9933ec6b96c0c1'
    audio = ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav'
    assert sha(audio) == info['audio_sha256']['original']
    pcm, rate = sf.read(audio, dtype='float32', always_2d=True)
    assert rate == 48000 and pcm.shape == (info['frames'], 2)
    external = Path('/Volumes/Inbox/Hearlo/experiments/b20-frame-diagnosis-v1')
    external.mkdir(exist_ok=False)
    (HERE/'data').symlink_to(external, target_is_directory=True)
    pcm.astype('<f4').tofile(external/'source-stereo.f32')
    (HERE/'phases.tsv').write_text(''.join(f"phase-{p['origin_mod32000']}\t{p['prefix_zeros16']}\n" for p in phases))
    source = ROOT/'Detector/Qwen/QwenDetector.cpp'
    text = source.read_text()
    declaration = '\nvoid captureLogits(int64_t,int64_t,const std::vector<int64_t>&,const std::vector<int64_t>&,const float*);\n'
    anchor = '        const auto* logits=output[0].GetTensorData<float>();'
    assert text.count(anchor) == text.count('namespace hearlo {') == 1
    text = text.replace('namespace hearlo {', declaration+'namespace hearlo {', 1)
    text = text.replace(anchor, anchor+'''\n        std::vector<int64_t> selectedIndices;
        for (auto cell:cells) for (auto k=cell-2;k<=cell;++k) selectedIndices.push_back(index(k)-4*first);
        ::captureLogits(end,first,cells,selectedIndices,logits);''', 1)
    captured = HERE/'QwenDetectorCapture.cpp'; captured.write_text(text)
    ort = ROOT/'build/deps/onnxruntime-1.31.0'
    ggml = ROOT/'.cache/nemotron-native-v1/runtime/build/metal-asr/bin'
    metal = BUILD/'Detector/Qwen/CMakeFiles/HearloQwenMetal.dir/MetalEncoder.cpp.o'
    args = ['/usr/bin/c++', '-std=c++17', '-O2', '-arch', 'arm64', '-mmacosx-version-min=14.0', '-DACCELERATE_NEW_LAPACK',
            '-Wall', '-Wextra', '-Werror', '-I'+str(ROOT/'Detector/Qwen'), '-I'+str(ROOT/'AudioCore/include'), '-I'+str(ort/'include'),
            str(HERE/'capture.cpp'), str(captured), str(metal), str(BUILD/'libHearloAudioCore.a'),
            str(ort/'lib/libonnxruntime.1.dylib'), str(ggml/'libggml-metal.0.dylib'), str(ggml/'libggml-base.0.dylib'),
            '-framework', 'Accelerate', '-Wl,-rpath,'+str(ort/'lib'), '-Wl,-rpath,'+str(ggml), '-o', str(external/'capture')]
    subprocess.run(args, check=True)
    command = [str(external/'capture'), str(MODEL), str(external/'source-stereo.f32'), str(leading), str(HERE/'phases.tsv'), str(external)]
    protocol = {'source_zip_sha256': info['source_zip_sha256'], 'source_start': source_start, 'source_frames': info['frames'],
                'analysis_source_origin': analysis_source_origin, 'analysis_first': analysis_first,
                'leading_zero_source_frames': leading, 'clock_hypotheses': phases, 'command': command,
                'phase_inference': 'All 368 candidate scheduling equations; two possible one-second-separated origins.',
                'scope': 'One frozen head; two clock reconstructions, not model or threshold search.',
                'exclude_first_seconds': 6, 'threshold': 0.005040474721221557, 'source_buffer_ms': 100,
                'stop': 'Require unique exact candidate parity after excluded prefix before attributing original failures. No model fitting or runtime changes in this diagnostic.',
                'limits': 'Missing pre-recording PCM replaced with zero for initialization only. Exact filter ring history absent for first 193 frames; do not score first 6 seconds. Processing timings are local GPU calls, not original device or physical latency.',
                'model_sha256': {name: sha(MODEL/name) for name in ('qwen-head.onnx','qwen-frontend.bin','qwen-encoder.bin')},
                'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in (source, ROOT/'Detector/Qwen/QwenDetector.hpp', HERE/'capture.cpp', captured, Path(__file__))},
                'binary_sha256': sha(external/'capture'), 'training': False, 'audio_uploaded': False}
    (HERE/'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2)+'\n')
    (HERE/'recorded-events.json').write_text(json.dumps({'replies': list(replies.values()), 'candidates': candidates, 'commands': commands})+'\n')
    print(json.dumps({'phases': phases, 'leading_source_zeros': leading, 'command': command}, indent=2))


if __name__ == '__main__':
    main()
