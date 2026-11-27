from v3 import *
import time
R=guard(labels=False);started=now();seq=sys.argv[1];assert seq in ['T1DUAL','T2SPIR'];dest=OUT/seq;dest.mkdir();model=Model()
assert sha(OUT/'DECLARED.md')==read(OUT/'MANIFEST.json')['declaration_sha256']
r6=ROOT/'audit/round6_mri';r5=ROOT/'audit/round5';mode='original' if seq=='T1DUAL' else 'repaired';rel=f'phaseB/mri/{seq}/{mode}/V12_features.npy'
verified=verify_from_manifest(r5,'round5_manifest.json',[rel]);verified.update(verify_from_manifest(r6,'FINAL_MANIFEST.json',[f'{seq}/records.json']+[f'{seq}/{a}-V12/{n}.npy' for a in ['M1','M3'] for n in ['hard','soft_f1','organ_probabilities']]))
rr=read(r6/seq/'records.json');dump(dest/'records.json',rr);feat=np.load(r5/rel,mmap_mode='r');normalizer=normalize if seq=='T1DUAL' else normalize_repaired
arms={'P1':('P1',1.,.5),'P2':('P2',1.,.5),'P3':('P3',1.,.5),'organ-only':('bare',1.,.5),'scale0.5':('base',.5,.5),'scale2':('base',2.,.5),'threshold0.4':('base',1.,.4),'threshold0.6':('base',1.,.6)}
assert read(OUT/'PARAMETERS.json')['organ_only']=='bare15'
arrays={}
for arm in arms:
 arrays[arm]=np.lib.format.open_memmap(dest/(arm+'.npy'),mode='w+',dtype=np.uint8,shape=(len(rr),2,4,12800))
baseprobs=np.lib.format.open_memmap(dest/'base_all15_probabilities.npy',mode='w+',dtype=np.float16,shape=(len(rr),28,28,15))
refs={a:{k:np.load(r6/seq/(tag+'-V12')/(k+'.npy'),mmap_mode='r') for k in ['hard','soft_f1']} for a,tag in [('V3-base','M1'),('V3-shift','M3')]}
index={a:dict(kind='reference',hard=str(r6/seq/(tag+'-V12')/'hard.npy'),soft_f1=str(r6/seq/(tag+'-V12')/'soft_f1.npy')) for a,tag in [('V3-base','M1'),('V3-shift','M3')]};index.update({a:dict(kind='packed',path=str(dest/(a+'.npy'))) for a in arms})
checks=[]
for start in range(0,len(rr),8):
 ids=list(range(start,min(start+8,len(rr))));f=np.asarray(feat[ids],np.float32);base=model.probability(f,seq).reshape(len(ids),28,28,15);baseprobs[ids]=base
 probs={a:(base if variant=='base' and scale==1 else model.probability(f,seq,variant,scale).reshape(len(ids),28,28,15)) for a,(variant,scale,th) in arms.items()}
 for j,i in enumerate(ids):
  im=normalizer(rr[i]['dicom'])[0]
  if i in [0,len(rr)//2,len(rr)-1]:
   p=pack(predict(base[j],im,rr[i],seq),320)
   for ki,k in enumerate(['hard','soft_f1']):assert np.array_equal(p[ki],refs['V3-base'][k][i]),(seq,i,k)
   checks.append(i)
  for a,(_,_,th) in arms.items():arrays[a][i]=pack(predict(probs[a][j],im,rr[i],seq,threshold=th),320)
 if start%80==0:print('MRI_SENSITIVITY',seq,start,len(rr),flush=True)
for a in list(arrays.values())+[baseprobs]:a.flush()
dump(dest/'index.json',index);dump(dest/'checks.json',dict(base_exact_match_indices=checks,logit_scale=model.scale,prompts={p:prompts(seq,p) for p in ['base','P1','P2','P3','bare']},verified=verified))
dump(dest/'ledger.json',dict(started=started,finished=now(),labels_read=False,reads=R));print('COMPLETE',seq,flush=True)
