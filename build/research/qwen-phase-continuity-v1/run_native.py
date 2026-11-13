import subprocess
import common as c

def main():
    assert c.read(c.HERE/'export-verification.json')['passed']
    runtime=c.read(c.HERE/'runtime.json');probe=c.Path(runtime['probe'])
    assert c.sha(probe/'Contents/XPCServices/HearloDetector.xpc/Contents/Resources/qwen-head.onnx')==runtime['head_sha256']
    source=c.ROOT/'build/research/b20-frame-diagnosis-v1/data/source-stereo.f32'
    assert c.sha(source)==c.read(c.HERE/'capture-protocol.json')['source_sha256']
    output=c.OUT/'native-replay';output.mkdir(exist_ok=False)
    args=[str(probe/'Contents/MacOS/HearloPlaybackReplay'),str(source),str(output/'gain48.f32'),str(output/'inference.json'),'mute','qwen-metal','--trace','960']
    c.save('native-protocol.json',{'command':args,'source_sha256':c.sha(source),'model_sha256':c.sha(c.HERE/'model.npz'),
        'source_buffer_ms':100,'digital_fixed_delay_ms':120,'render_defer_ms':10,'hardware_used':False,'cloud_used':False,
        'scope':'Same 20ms callback and half-period render prototype as previous listened candidate; full source-zero run with the new single head.'})
    with (output/'run.log').open('w') as log:subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Full native replay complete',flush=True)

if __name__=='__main__':main()
