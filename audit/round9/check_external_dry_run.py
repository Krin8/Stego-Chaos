from pathlib import Path
import json,sys,os,runpy,hashlib,datetime
P=Path(__file__).resolve().parent
inventory=P/'DRY_RUN_IMAGES.json';frozen=P/'FROZEN_V31.json';opened=[]
images={str(Path(r['dicom']).resolve()) for r in json.loads(inventory.read_text())['images']}
def hook(ev,args):
 if ev=='socket.connect':raise PermissionError('network forbidden')
 if ev!='open' or isinstance(args[0],int):return
 path=str(Path(os.fsdecode(args[0])).resolve());mode,flags=args[1:3];write=isinstance(mode,str) and any(c in mode for c in 'wax+') or isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
 if write:
  if not Path(path).is_relative_to(P):raise PermissionError('write outside round9')
  return
 if path in images or any(t in path.lower() for t in ['/ground/','/labels/','/masks/','phase0_label','scoring_masks']):raise PermissionError('dryrun attempted image/label access '+path)
 opened.append(path)
sys.dont_write_bytecode=True;sys.addaudithook(hook)
sys.argv=[str(P/'external_eval_v31.py'),'--images',str(inventory),'--output',str(P/'external_dry_run_verified'),'--dry-run']
try:runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit as e:
 assert e.code in (None,0)
d=json.loads((P/'external_dry_run_verified/DRY_RUN.json').read_text());contract=json.loads(frozen.read_text());assert d['configuration']==contract['settings'];assert not d['label_files_opened'];assert not d['external_data_run'];assert all(p not in images for p in opened)
with (P/'EXTERNAL_DRY_RUN_VERIFICATION.json').open('x') as f:json.dump(dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='PASS',opened=opened,image_or_label_accesses=0,network_accesses=0,settings_match=True,mode='dryrun only; no inference or external dataset',source_sha256=hashlib.sha256((P/'external_eval_v31.py').read_bytes()).hexdigest()),f,indent=2)
print('PASS: frozen settings match; audited no image/label/network access')
