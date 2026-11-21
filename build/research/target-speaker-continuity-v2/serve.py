"""Serve a new audition while sharing the original WAVs and local feedback handler."""
import argparse
import hashlib
import importlib.util
import json
from http.server import ThreadingHTTPServer
from pathlib import Path

here=Path(__file__).resolve().parent
prior=here.parent/'target-speaker-audition-v1'
spec=importlib.util.spec_from_file_location('v1_audition_server',prior/'serve.py')
server_lib=importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_lib)
folder=here/'listen'
manifest=folder/'manifest.json'
server_lib.package=hashlib.sha256(manifest.read_bytes()).hexdigest()
server_lib.base.FILES['/']=(folder/'index.html','text/html; charset=utf-8')
server_lib.base.FILES['/manifest.json']=(manifest,'application/json')
server_lib.base.FILES['/current.wav']=(folder/'current.wav','audio/wav')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=57170)
    parser.add_argument('--feedback-dir',type=Path,default=here/'feedback')
    args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),server_lib.Handler)
    server.feedback_dir=args.feedback_dir
    server.serve_forever()
