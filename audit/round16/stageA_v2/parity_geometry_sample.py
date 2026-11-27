"""Partial gate f: frozen raw-HU geometry block on the same8 local CHAOS rows as g."""
import os,sys
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
import ast,json,hashlib,shutil
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import pydicom
from frozen_reuse import ROOT,SEGMENT,NAMING,source_block,REUSED
OUT=Path(__file__).resolve().parent;SCR=Path.home()/'stego_scratch/round16_v2'
source=NAMING.read_text();tree=ast.parse(source)
outer=next(n for n in tree.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(i, r)' and ast.unparse(n.iter)=='enumerate(rr)')
nodes=[n for n in outer.body if n.lineno>=29 and n.end_lineno<=38]
assert nodes[0].lineno==29 and nodes[-1].end_lineno==38
source_block(NAMING,29,38,'raw_geometry_verbatim')
GEOMETRY=compile(ast.Module(body=nodes,type_ignores=[]),str(NAMING),'exec')
# Function names and bodies are taken verbatim; no implementation rewritten.
ns={'np':np,'ndi':ndi};node=next(n for n in ast.parse(SEGMENT.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='largest');source_block(SEGMENT,node.lineno,node.end_lineno,'largest');exec(compile(ast.Module(body=[node],type_ignores=[]),str(SEGMENT),'exec'),ns)
def geometry(hu,record):
 geom=np.zeros((1,784,5),np.float32);centres_xy=np.zeros((1,784,2),np.float32);yy,xx=np.mgrid[-5:6,-5:6];disk=xx*xx+yy*yy<=25
 env={'np':np,'ndi':ndi,'largest':ns['largest'],'hu':hu,'r':record,'i':0,'disk':disk,'geom':geom,'centres_xy':centres_xy};exec(GEOMETRY,env);return geom[0],centres_xy[0]
if __name__=='__main__':
 n=ROOT/'audit/naming';rr=json.loads((n/'image_records.json').read_text());ref=np.load(n/'body_patch_geometry.npy',mmap_mode='r');xy=np.load(n/'patch_centres_xy.npy',mmap_mode='r');indices=[v['image_index'] for v in json.loads((OUT/'FEATURE_PARITY.json').read_text())['rows']];results=[];hashes={}
 for i in indices:
  if shutil.disk_usage(SCR).free/2**30<15:raise RuntimeError('STOP below15GiB')
  p=Path(rr[i]['dicom'])
  if p.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
  hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();ds=pydicom.dcmread(p);hu=ds.pixel_array.astype(np.float32)*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0));g,cent=geometry(hu,rr[i]);results.append({'image_index':i,'geometry_bitwise_equal':bool(np.array_equal(g,ref[i])),'centres_bitwise_equal':bool(np.array_equal(cent,xy[i])),'geometry_max_abs_difference':float(np.abs(g-ref[i]).max()),'centres_max_abs_difference':float(np.abs(cent-xy[i]).max())})
 passed=all(v['geometry_bitwise_equal'] and v['centres_bitwise_equal'] for v in results)
 data={'test':'f partial raw geometry and float32 centres, eight local slices only','pass_on_sample':passed,'full_gate_f':'INCOMPLETE until all1869 raw inputs available','rows':results,'source_reuse':REUSED,'input_sha256':hashes,'label_opens':0,'producer':str(Path(__file__))}
 (OUT/'GEOMETRY_SAMPLE_PARITY.json').write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data),flush=True)
 if not passed:raise RuntimeError('STOP raw geometry parity failed')
