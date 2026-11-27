from helpers import *
READS=guard('A')
def guard(stage):return READS,[]
def source_hashes():return {f.name:sha(f) for f in [OUT/'helpers.py',OUT/'full_helpers.py',OUT/'stage_a.py']}
for name in ('image_records.json','fixed_slices.json'):
 if not (OUT/name).exists():dump(OUT/name,read(BASE/name))
if not (OUT/'PROTOCOL.json').exists():
 v=read(BASE/'PROTOCOL.json');v['exploratory']='All20 MRI patients previously scored; fullframe body-token fits; K16/32 gated merging';v['preprocessing']['crop']='full frame, no crop';v['clustering']['K']=[8,16,32];v['clustering']['scopes']=['transductive'];v['clustering']['fit']='tokens with centres inside unchanged Otsu body mask';v['declaration_sha256']=sha(OUT/'DECLARED.md');dump(OUT/'PROTOCOL.json',v)
def normalize(path):
 im,body,_,flags=p.normalize(path);assert im.shape[0]==im.shape[1];return im,body,[0,0,im.shape[0]],flags
geometry=p.geometry;image_tensor=p.image_tensor;crop_image=p.crop_image;distances=p.distances;select_n2=p.select_n2;predict=p.predict;OBJECTS=p.OBJECTS;ORGANS=p.ORGANS

def multi_subsets(meta,naming):
 z=np.array(naming['z_scores']);n2=naming['N2'];out={}
 for o in ('liver','spleen','kidney'):
  base=naming['N3'][o]
  if base is None:out[o]=[];continue
  cutoff=.5*z[:,OBJECTS.index(o)].max();selected={base}
  for v in meta['N2_stats']:
   c=v['cluster']
   if not v['area']:continue
   region=(v['x']<.5 and v['y']<.5) if o=='liver' else (v['x']>.5 and v['y']>.5 and c!=n2['liver']) if o=='spleen' else (v['y']>.5 and c not in (n2['liver'],n2['spleen']))
   if region and z[c,OBJECTS.index(o)]>=cutoff:selected.add(c)
  out[o]=sorted(selected)
 return out

def predict_multi(f,im,r,centers,temp,subsets):
 d=p.distances(f,centers);raw=d.argmin(1).reshape(28,28);w=np.exp(-(d-d.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True);out={kind:np.zeros((4,*im.shape),np.uint8) for kind in ('hard','soft_f1')}
 for o in ('liver','spleen','kidney'):
  subset=subsets[o]
  if not subset or r['flags']['constant'] or r['flags']['empty_body']:continue
  hard=p.inverse_grid(np.isin(raw,subset).astype(np.float32),r,'nearest',0)>=.5;soft=p.guided(im,p.inverse_grid(w[:,subset].sum(1).reshape(28,28),r,'bilinear',0))>=.5
  for kind,mask in (('hard',hard),('soft_f1',soft)):
   if o=='kidney':
    parts=p.side_components(mask,r['body_bbox'],kind!='hard')
    for idx,q in zip((1,2),parts):out[kind][idx]=p.finish(q) if kind!='hard' else q
   else:
    idx=0 if o=='liver' else 3;out[kind][idx]=p.finish(p.largest(mask,np.ones((3,3),int))) if kind!='hard' else mask
 return out
