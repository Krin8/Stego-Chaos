"""Prove training inputs are locally readable before launching a long run."""
from common import *
import signal,time
from src_eagle.utils import load_config,labels_closed
from src_eagle.data import CTImages
cfg=load_config(track('src_eagle/configs/ct_seed0_full.json'));data=CTImages(cfg)
def timeout(signum,frame):raise TimeoutError('A training image read exceeded20 seconds; no training started')
signal.signal(signal.SIGALRM,timeout)
completed=[];start=time.monotonic()
try:
    with labels_closed():
        for i in data.indices('train'):
            signal.alarm(20);p=track(data.records[i]['image']);signal.alarm(0)
            completed.append(i)
            if len(completed)%200==0:print('hashed training images',len(completed),flush=True)
    dump('input_preflight.json',dict(passed=True,images=len(completed),seconds=time.monotonic()-start,labels_opened=0))
except Exception as e:
    signal.alarm(0)
    dump('input_preflight.json',dict(passed=False,images=len(completed),blocked_index=i,blocked_image=data.records[i]['image'],error=repr(e),labels_opened=0))
    raise
