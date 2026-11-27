from pathlib import Path
import subprocess,sys,os,datetime
O=Path(__file__).resolve().parent
for seq in ['T1DUAL','T2SPIR']:
 for arm in ['original_crop_all','original_crop_body','full_frame_all','full_frame_body']+(['repair_full_body'] if seq=='T2SPIR' else []):
  print(datetime.datetime.now(datetime.timezone.utc).isoformat(),'START',seq,arm,flush=True)
  with (O/f'stageA_{seq}_{arm}.log').open('x') as log:
   subprocess.run([sys.executable,'-u',str(O/'stage_a.py'),seq,arm],stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
  print(datetime.datetime.now(datetime.timezone.utc).isoformat(),'DONE',seq,arm,flush=True)
