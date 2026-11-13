"""Use existing output-queue time for detection before committing the audio block."""
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=Path('/Volumes/Inbox/Hearlo/experiments/qwen-render-deadline-v1')
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-onset-adapted-b22')
IDENTITY='666AADDC7B21F861D8BA9A1885D7F797AA3B4B54'
def run(args,**kwargs):subprocess.run([str(a) for a in args],check=True,**kwargs)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(exist_ok=False);(HERE/'data').symlink_to(OUT,target_is_directory=True)
    text=(ROOT/'Tests/Raw10PlaybackReplay.mm').read_text()
    text=text.replace('"../Shared/ProcessingStrength.hpp"','"'+str(ROOT/'Shared/ProcessingStrength.hpp')+'"')
    text=text.replace('48000,quantum,delay,&analysis,1','48000,quantum,delay,nullptr,1')
    text=text.replace('            const uint32_t totalDelay=delay+quantum;',
        '            const uint32_t totalDelay=delay+quantum;\n            require(quantum==960,"This scheduling prototype requires a 20 ms callback");\n            double renderMarginMinMs=1000,renderWorkMaxMs=0;')
    anchor='                require(playback->process()==hearlo::PlaybackRead::processed,"Playback worker failed");'
    assert text.count(anchor)==1
    text=text.replace(anchor,'''                // Analysis sees only the just-captured block. The queued output is
                // still consumed at the next original callback, so no latency is added.
                if(start<frames) analysis.submit(samples,quantum,start);
                const auto nextCallback=deadline+std::chrono::duration<double>(double(quantum)/48000);
                const auto renderAt=nextCallback-std::chrono::milliseconds(10);
                while(Clock::now()<renderAt){pump();std::this_thread::sleep_for(std::chrono::microseconds(100));}
                pump();
                const auto renderStarted=Clock::now();
'''+anchor+'''
                const auto rendered=Clock::now();
                renderWorkMaxMs=std::max(renderWorkMaxMs,std::chrono::duration<double,std::milli>(rendered-renderStarted).count());
                renderMarginMinMs=std::min(renderMarginMinMs,std::chrono::duration<double,std::milli>(nextCallback-rendered).count());
                if(rendered>=nextCallback) { std::cerr<<"source48="<<start<<" margin_ms="<<renderMarginMinMs<<" work_max_ms="<<renderWorkMaxMs<<" callback_late_max_ms="<<maxCallbackLateMs<<std::endl; throw std::runtime_error("Deferred render missed the unchanged output deadline"); }''')
    text=text.replace('NSDictionary* report=@{','NSDictionary* report=@{@"render_margin_min_ms":@(renderMarginMinMs),@"render_work_max_ms":@(renderWorkMaxMs),@"render_defer_ms":@10,',1)
    source=HERE/'DeferredPlaybackReplay.mm';source.write_text(text)
    flags={line.split(' = ',1)[0]:line.split(' = ',1)[1] for line in (BUILD/'Detector/CMakeFiles/HearloPlaybackReplay.dir/flags.make').read_text().splitlines() if ' = ' in line}
    run(['/usr/bin/clang++',*shlex.split(flags['OBJCXX_DEFINES']),*shlex.split(flags['OBJCXX_INCLUDES']),*shlex.split(flags['OBJCXX_FLAGS']),'-c',source,'-o',OUT/'replay.o'])
    probe=OUT/'HearloDeferredReplay.app'
    run(['/bin/cp','-cR',BUILD/'Detector/HearloPlaybackReplay.app',probe])
    args=shlex.split((BUILD/'Detector/CMakeFiles/HearloPlaybackReplay.dir/link.txt').read_text())
    replace={'CMakeFiles/HearloPlaybackReplay.dir/__/Tests/Raw10PlaybackReplay.mm.o':str(OUT/'replay.o'),
        'HearloPlaybackReplay.app/Contents/MacOS/HearloPlaybackReplay':str(probe/'Contents/MacOS/HearloPlaybackReplay')}
    run([replace.get(a,a) for a in args],cwd=BUILD/'Detector')
    run(['codesign','--force','--sign',IDENTITY,'--timestamp=none','--options','runtime',probe])
    run(['codesign','--verify','--deep','--strict',probe])
    baseline=BUILD/'Detector/HearloPlaybackReplay.app/Contents/XPCServices/HearloDetector.xpc'
    service=probe/'Contents/XPCServices/HearloDetector.xpc'
    for file in ['MacOS/HearloDetector','Resources/qwen-head.onnx','Resources/qwen-encoder.bin','Resources/qwen-frontend.bin']:
        assert sha(baseline/'Contents'/file)==sha(service/'Contents'/file)
    protocol={'probe':str(probe),'change':'Analyze immediately; render halfway through the existing 20 ms output-queue period, retaining 10 ms scheduling margin.',
        'callback_ms':20,'queue_prefill_ms':20,'source_buffer_ms':100,'fixed_digital_output_delay_ms':120,
        'render_defer_ms':10,'detector_and_weights_bitwise_unchanged':True,'envelope_and_threshold_unchanged':True,
        'hardware_used':False,'cloud_used':False,'product_modified':False,'new_training':False,
        'gate':'Identical full-meeting ordered commands; fewer short recovery gaps; no output deadline missed; native gain verified and known-normal regression.',
        'scope':'20 ms callback scheduling prototype; device-worker integration and physical latency are not yet verified.',
        'source_sha256':sha(source),'executable_sha256':sha(probe/'Contents/MacOS/HearloPlaybackReplay')}
    (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Isolated scheduling runtime ready',flush=True)

if __name__=='__main__':main()
