"""Owned fake subprocess only; no audio devices or application launch."""
import json
import os
from pathlib import Path
import plistlib
import select
import signal
import subprocess
import sys
import tempfile


def worker():
    args=sys.argv[1:];assert args[0]=='tap'
    options=dict(zip(args[1::2],args[2::2]))
    assert options['--acoustic-threshold']=='0.995'
    assert options['--processing-strength']=='gentle' and options['--processing-enabled']=='0'
    assert options['--owner-pid']==str(os.getppid())
    def emit(event,**fields):print(json.dumps(dict(event=event,stream_epoch=1,**fields)),flush=True)
    def stop(*_):emit('finished');sys.exit(0)
    signal.signal(signal.SIGTERM,stop)
    emit('route_prepared');emit('started')
    frames=revision=1;enabled=False;strength='gentle'
    while True:
        if select.select([sys.stdin],[],[],.02)[0]:
            command=sys.stdin.readline().strip()
            if not command:stop()
            if command!='ping':
                assert command in ['pause','resume','strong'],command
                enabled=command!='pause';revision+=1
                if command=='strong':strength='strong'
                emit('processing_requested')
        frames+=960
        emit('progress',frames=frames,layout_errors=0,nonzero_input_frames=frames,nonzero_output_frames=frames,
             analysis={'detector':{'state':'ready' if enabled else 'disabled','requests':revision,
                       'applied_control_revision':revision,'applied_strength':strength}},
             playback={'detection':{'accepted':revision if enabled else 0}})


def main():
    with tempfile.TemporaryDirectory(prefix='hearlo-raw10-bridge-') as temp:
        root=Path(temp);app=root/'Fixture.app';(app/'Contents/MacOS').mkdir(parents=True)
        (app/'Contents/Info.plist').write_bytes(plistlib.dumps({'CFBundleIdentifier':'com.gravtice.hearlo.raw10.fixture','CFBundleExecutable':'fixture','CFBundlePackageType':'APPL'}))
        (app/'Contents/MacOS/fixture').write_text('#!/bin/sh\nexit 0\n');(app/'Contents/MacOS/fixture').chmod(0o700)
        fake=root/'worker';fake.write_text('#!'+sys.executable+'\n'+Path(__file__).read_text());fake.chmod(0o700)
        result=subprocess.run([sys.argv[1],str(fake),str(app)],capture_output=True,text=True,timeout=15)
        print(result.stdout,end='');print(result.stderr,end='',file=sys.stderr)
        assert result.returncode==0,result


if __name__=='__main__':worker() if len(sys.argv)>1 and sys.argv[1]=='tap' else main()
