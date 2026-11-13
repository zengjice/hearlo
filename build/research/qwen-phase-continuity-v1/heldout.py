import subprocess
import numpy as np
import common as c

def main():
    assert c.read(c.HERE/'train-evaluation.json')['passed']
    inputs=c.read(c.HERE/'inputs.json');assert 'p05' not in [p['name'] for p in inputs['phases']]
    path=c.OUT/'p05-input.f32';np.fromfile(c.OUT/'native/p0/analysis16.f32',dtype='<f4')[8000:].tofile(path)
    manifest=c.HERE/'p05.tsv';manifest.write_text(f'p05\tanalysis16\t{path}\n')
    with (c.HERE/'p05-capture.log').open('w') as log:
        subprocess.run([str(c.OUT/'capture'),str(c.ROOT/'build/models/qwen-onset-adapted-b22'),str(manifest),str(c.OUT/'native')],stdout=log,stderr=subprocess.STDOUT,check=True)
    c.save('heldout-input.json',{'origin_seconds':.5,'used_for_training':False,'same_recording':True,'independent_generalization':False,
        'source_sha256':c.sha(path),'initial_model_sha256':c.sha(c.INITIAL),'final_model_sha256':c.sha(c.HERE/'model.npz')})
    subprocess.run([str(c.ROOT/'.venv/bin/python'),str(c.HERE/'evaluate.py'),'heldout'],check=True)

if __name__=='__main__':main()
