from common import *
from types import SimpleNamespace
from src2.correspondence import feature_neighbors
from scipy import ndimage as nd

def main():
 overlap();start=time.monotonic()
 metadata=read(track(A/'eagle_e1/preflight/cue_summary.json'));cmap={i:j for j,i in enumerate(metadata['ids'])}
 oldcue=Rows(A/'eagle_e1/preflight/cues.npy',FIT,cmap)
 oldgrid=Rows(A/'naming/inductive_s0_grids.npy',FIT)
 raw=Rows(A/'improve/B2_448_features.npy',FIT)
 r4=read(track(A/'eagle_r4/grid_seal.json'))['rows'];r3=read(track(A/'eagle_r3/prediction_seal.json'))['rows']
 cues=np.empty((len(FIT),28,28),np.uint8);sums=np.zeros((2,9,768),'d');ns=np.zeros(9,int)
 counts=np.zeros(10,int);checks=[];changed=0
 desc=[]
 for j,i in enumerate(FIT):
  r=REC[i];q=A/'eagle_gate1h/train_predictions'/f'{i:04}.npz'
  with np.load(track(q,r3[str(i)]['native_sha256'])) as z:v=inverse(z['original_field'],r['box'])
  im=image(r['image']);assert INPUTS[Path(r['image']).resolve()]==r3[str(i)]['image_sha256']
  teacher=finish(guided(im,v)>=.30)
  with np.load(track(A/'eagle_r4/grid'/f'{i:04}.npz',r4[str(i)]['sha256'])) as z:assert np.array_equal(pack(teacher),z['T1_0.30'])
  lab,n=nd.label(im>.05,np.ones((3,3)));assert n
  ar=np.bincount(lab.ravel());ar[0]=0;body=patch(nd.binary_fill_holes(lab==ar.argmax()),r['box'])
  cue=np.where(body,np.where(patch(teacher,r['box']),8,oldgrid[i].reshape(28,28)),9).astype('B')
  assert np.array_equal(cue,oldcue[i]),('cue parity',i)
  cues[j]=cue;counts+=np.bincount(cue.ravel(),minlength=10)
  t=token(raw,i);u=F.normalize(t+0,dim=1)
  a,ai=medoids(flat(t),cue);b,bi=medoids(flat(u),cue);sums[0]+=a;sums[1]+=b;ns+=ai>=0;changed+=int((ai!=bi).sum())
  if (j+1)%100==0:print('fit12 prototypes/cues',j+1,len(FIT),round(time.monotonic()-start,1),flush=True)
 present=ns>0;centers=sums[:,present]/ns[present][None,:,None];centers=(centers/np.linalg.norm(centers,axis=2,keepdims=True)).astype('f');liver=int(np.flatnonzero(np.flatnonzero(present)==8)[0])
 np.save(PF/'cues.npy',cues);np.save(PF/'prototypes.npy',centers)
 put(PF/'cue_summary.json',dict(ids=FIT,class_counts=counts.tolist(),class_image_counts=ns.tolist(),present=np.flatnonzero(present).tolist(),liver=liver,medoid_changes=changed,teacher_parity=len(FIT),seconds=time.monotonic()-start))
 # Use the unchanged project helper, restricted to fit12 rows by construction.
 store=SimpleNamespace(array=raw,records=REC,indices=lambda split:FIT)
 nb,meta=feature_neighbors(store,30);assert np.all(nb>=0)&np.all(nb<len(FIT))
 np.save(PF/'neighbors.npy',nb);put(PF/'neighbors.json',dict(**meta,fit_patients=FITPAT,sampling_topk=7))
 cfg=config();ex=KeyExtractor(cfg,'mps');photos=Images(cfg,FIT)
 keys=[]
 with torch.inference_mode():
  for st in range(0,len(PANEL),4):keys.append(ex(photos.batch(PANEL[st:st+4])).cpu())
 k=torch.cat(keys);np.save(PF/'panel_keys.npy',k.permute(0,2,3,1).reshape(-1,784,2304).numpy())
 ex.close();del ex;torch.mps.empty_cache()
 for seed in [0,1]:
  torch.manual_seed(seed);h=ResidualHead().eval().requires_grad_(False)
  for j,i in enumerate(PANEL):
   t=token(raw,i);rr=h.residual(k[j:j+1]);u=h(t,k[j:j+1]);pa=soft(flat(t),centers[0]);pb=soft(flat(u),centers[1]);im=image(REC[i]['image']);ga=guided(im,inverse(pa[:,liver].reshape(28,28),REC[i]['box']));gb=guided(im,inverse(pb[:,liver].reshape(28,28),REC[i]['box']))
   ma,mb=finish(ga>=.3),finish(gb>=.3)
   row=dict(index=i,patient=REC[i]['patient'],seed=seed,residual=float(rr.abs().max()),sum_bitwise=torch.equal((t+rr).view(torch.int32),t.view(torch.int32)),token_max=float((u-t).abs().max()),soft_max=float(np.abs(pa-pb).max()),liver_soft_max=float(np.abs(pa[:,liver]-pb[:,liver]).max()),native_diff=int((ma!=mb).sum()),scored_diff=int(np.unpackbits(pack(ma)^pack(mb)).sum()))
   row['passed']=row['residual']==0 and row['sum_bitwise'] and row['token_max']<=1e-6 and row['soft_max']<=1e-6 and row['native_diff']==0 and row['scored_diff']==0;checks.append(row)
 put(PF/'init_checks.json',checks)
 out=dict(passed=all(r['passed'] for r in checks),label_reads=0,fit_slices=len(FIT),heldout_slices=len(HELD),parameters=sum(v.numel() for v in h.parameters()),trainable_parameters=sum(v.numel() for v in ResidualHead().parameters()),seconds=time.monotonic()-start,files={q.name:sha(q) for q in PF.iterdir() if q.is_file()})
 put(PF/'prepare_seal.json',out);seal(PF/'prepare_seal.json');print('preflight',json.dumps({k:v for k,v in out.items() if k!='files'}),flush=True)
 if not out['passed']:raise RuntimeError('Initialization gate failed; no training')
if __name__=='__main__':main()
