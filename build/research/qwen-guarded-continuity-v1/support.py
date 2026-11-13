from pathlib import Path
import json
import evaluate as evaluation

c=evaluation.c
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PHASE=evaluation.PHASE
OUT=Path('/Volumes/Inbox/Hearlo/experiments/qwen-guarded-continuity-v1')
BUILD=Path('/Volumes/Inbox/Hearlo/build/gravtice-onset-adapted-b22')
def save(name,value):
    with (HERE/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
