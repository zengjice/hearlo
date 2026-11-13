import subprocess
from support import *

def main():
    assert c.read(HERE/'export-verification.json')['passed']
    runtime=c.read(HERE/'runtime.json');probe=Path(runtime['probe'])
    assert c.sha(probe/'Contents/XPCServices/HearloDetector.xpc/Contents/Resources/qwen-head.onnx')==runtime['head_sha256']
    source=ROOT/'build/research/b20-frame-diagnosis-v1/data/source-stereo.f32'
    assert c.sha(source)==c.read(PHASE/'capture-protocol.json')['source_sha256']
    output=OUT/'native-replay';output.mkdir(exist_ok=False)
    args=[str(probe/'Contents/MacOS/HearloPlaybackReplay'),str(source),str(output/'gain48.f32'),str(output/'inference.json'),'mute','qwen-metal','--trace','960']
    save('native-protocol.json',{'command':args,'source_sha256':c.sha(source),'head_sha256':runtime['head_sha256'],
        'source_buffer_ms':100,'digital_fixed_delay_ms':120,'render_defer_ms':10,'hardware_used':False,'cloud_used':False,
        'scope':'Shared F32 Metal encoder, original entry head plus adapted continuation head; unchanged half-period render prototype.',
        'gates':{'third_full_6db_min':.85,'first_full_6db_must_not_regress':True,'second_full_6db_max_regression':.01,
                 'full_native_requests':5793,'output_deadline_misses':0,'ordered_decisions_exact':True,'gain_exact':True}})
    with (output/'run.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Full native replay complete',flush=True)

if __name__=='__main__':main()
