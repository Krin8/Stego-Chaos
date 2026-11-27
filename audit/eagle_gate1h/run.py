from common import *
import argparse,time
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from src2.preprocessing import load_image,crop_image,image_tensor
from src2.metrics import scores,aggregate,counts
from PIL import Image

threadpool_limits(4)
ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['predict','score']);ap.add_argument('--split',choices=['train','val'],default='train');args=ap.parse_args()
START=time.monotonic()
if args.split=='val':
    decision=read(OUT/'decision.json');assert decision['selected'] is not None,'Validation remains closed'
else:decision=None
cfg=read('src_eagle/configs/ct_seed0_full.json');cfg['_root']=str(ROOT)
records=read('audit/naming/image_records.json');ids=[i for i,r in enumerate(records) if r['split']==args.split]
names=read('audit/naming/inductive_s0_naming.json');chosen=names['N2']['selected_cluster'];temp=names['temperature']
manifest=read('audit/naming/stageA_manifest.json')
assert sha(ROOT/'audit/naming/stageA_manifest.json')==(ROOT/'audit/naming/stageA_manifest.sha256').read_text().split()[0]
center_path='audit/final_pipeline_n3/inductive_seed0_centers.npy'
for name in ['inductive_s0_naming.json','inductive_s0_centers.npy','inductive_s0_grids.npy','image_records.json']:
    path=ROOT/center_path if name=='inductive_s0_centers.npy' else ROOT/'audit/naming'/name
    assert sha(path)==manifest['output_sha256'][name],name
centers=array(center_path);rawgrids=array('audit/naming/inductive_s0_grids.npy')
fns=reuse('audit/final_pipeline/segment_ct.py',['inverse_grid','resize224','largest','guided','distances','predict_features'])
inverse_grid=fns['inverse_grid'];resize224=fns['resize224'];predict_features=fns['predict_features']
for name in ['common.py','run.py','PROTOCOL.md']:track(OUT/name)
for name in ['src_eagle/backbone.py','src2/backbone.py','src2/preprocessing.py','src2/metrics.py','audit/eagle_fix/common.py']:track(name)
cal=read('audit/eagle_gate0/calibration.json');sig_rgb=cal['sigma_rgb'];sig=np.array(cal['sigma_texture'])
cue_names=['V2_8','V5_4'] if not decision else [decision['selected']]
taus=[.3,.5,.7] if args.split=='train' else [.5]
variants=['hard','F1']+[f'{v}_t{t:.1f}_{p}' for v in cue_names for t in taus for p in ['hard','F1']]
folder=OUT/(args.split+'_predictions')

def finish_field(field,im,r):
    soft=inverse_grid(field,r,mode='bilinear',outside=0)
    p=fns['largest'](fns['guided'](im,soft)>=.5,np.ones((3,3),int));p=ndi.binary_fill_holes(p)
    yy,xx=np.mgrid[-3:4,-3:4]
    return ndi.binary_closing(np.pad(p,3),structure=xx*xx+yy*yy<=9)[3:-3,3:-3]

def construct(key,normalized):
    # Reuse Gate0's exact image preparation function through its globals.
    prep_ns['images']=[normalized];prep_ns['lookup']={0:0}
    _,_,d,body,pos,small,rgb,_=prep_ns['prep'](0)
    x=np.array(key,dtype=np.float32).reshape(784,2304);x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    seg=np.maximum(x@x.T,0);seg/=seg.max()
    c2=np.exp(-((rgb[:,None]-rgb[None,:])**2).sum(-1)/(2*sig_rgb**2))*local
    z=d/sig;c3=np.exp(-.5*((z[:,None]-z[None,:])**2).sum(-1))*local
    c4=c3*np.exp(-.5*((pos[:,None]-pos[None,:])**2).sum(-1)/.25**2)
    output={}
    for name,pixel,keep,k in [('V2_8',c2,np.arange(784),8),('V5_4',c4,np.flatnonzero(body),4)]:
        if name not in cue_names:continue
        assert len(keep)>=18
        w=(seg+pixel)[np.ix_(keep,keep)].astype(np.float64);degree=w.sum(1)
        lap=np.eye(len(w))-w/np.sqrt(degree[:,None]*degree[None,:]);_,vec=eigh(lap,check_finite=False,driver='evr')
        labels=KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit_predict(np.ascontiguousarray(vec[:,1:k+1]))
        out=np.full(784,8,dtype=np.uint8);out[keep]=labels;output[name]=out.reshape(28,28)
    return output

if args.stage=='predict':
    assert not folder.exists(),'Refuse to overwrite prediction outputs'
    folder.mkdir()
    # Entire prediction stage forbids label and score files, including read-only opens.
    def no_labels(event,a):
        if event=='open' and not isinstance(a[0],int):
            name=str(a[0]);mode=a[1]
            if not (isinstance(mode,str) and any(c in mode for c in 'wax+')) and any(t in name for t in ['/Ground/','/labels/','scoring_masks','_scores.json','_results.json']):raise PermissionError('Stage A labels closed: '+name)
    sys.addaudithook(no_labels)
    tokens=array('audit/improve/B2_448_features.npy')
    plan=read('audit/eagle_diag/feature_plan.json');lookup={i:j for j,i in enumerate(plan['extraction_ids'])};anchor_lookup={i:j for j,i in enumerate(plan['anchors'])}
    oldkeys=array('audit/eagle_diag/sample_keys.npy');oldimages=array('audit/eagle_diag/sample_images.npy')
    gate_seal=read('audit/eagle_gate0/stageA_seal.json')
    assert sha(ROOT/'audit/eagle_gate0/cues.npz')==gate_seal['outputs']['cues.npz']
    oldcues=np.load(track('audit/eagle_gate0/cues.npz'),allow_pickle=False)
    prep_ns=reuse('audit/eagle_gate0/run.py',['prep'])
    mu=np.array(cfg['preprocessing']['mean'])[:,None,None];sd=np.array(cfg['preprocessing']['std'])[:,None,None]
    yy,xx=np.mgrid[:28,:28];coord=np.stack([yy.ravel(),xx.ravel()],1);local=((coord[:,None]-coord[None,:])**2).sum(-1)<=1
    prep_ns.update(mu=mu,sd=sd,coord=coord)
    first=plan['anchors'][0];actual=construct(oldkeys[lookup[first]],oldimages[lookup[first]])
    assert all(np.array_equal(actual[v],oldcues[v][0]) for v in cue_names),'Gate0 recomputation differs'
    dump(args.split+'_parity.json',dict(index=first,gate0_cues_bitwise_equal=True))
    extractor=None;output_hashes={};duration=[]
    for j,i in enumerate(ids):
        start=time.monotonic();r=records[i];im=load_image(track(r['image']),cfg)
        if i in anchor_lookup:cue={v:oldcues[v][anchor_lookup[i]] for v in cue_names}
        else:
            if i in lookup:key=oldkeys[lookup[i]];normalized=oldimages[lookup[i]]
            else:
                if extractor is None:
                    from src_eagle.backbone import KeyExtractor
                    track('src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')
                    extractor=KeyExtractor(cfg,'cpu')
                    assert not extractor.model.training and all(not p.requires_grad for p in extractor.model.parameters())
                # Single-slice extraction preserves memory and cached sample numerical behavior.
                batch=image_tensor(crop_image(im,r['box']),cfg)[None]
                key=extractor(batch).permute(0,2,3,1).reshape(784,2304).cpu().numpy();normalized=batch[0].numpy()
            cue=construct(key,normalized)
        feature=np.asarray(tokens[i]);d=fns['distances'](feature,centers)
        grid=d.argmin(1).reshape(28,28);assert np.array_equal(grid,rawgrids[i]),'Original K8 assignments changed'
        hardpatch=grid==chosen if chosen is not None else np.zeros((28,28),bool)
        z=-(d-d.min(1,keepdims=True))/temp;w=np.exp(z);w/=w.sum(1,keepdims=True)
        field=w[:,chosen].reshape(28,28) if chosen is not None else np.zeros((28,28),np.float32)
        hard,f1=predict_features(feature,im,r,centers,dict(liver_clusters=[] if chosen is None else [chosen],temperature=temp))
        assert np.array_equal(f1,finish_field(field,im,r))
        saved=dict(hard=hard,F1=f1,original_field=field,original_hard_patch=hardpatch,**cue)
        for v,g in cue.items():
            for tau in taus:
                voted=np.zeros((28,28),bool);soft=np.zeros((28,28),np.float32)
                for c in range(8):
                    m=g==c
                    if m.any() and hardpatch[m].mean()>=tau:voted[m]=True;soft[m]=field[m].mean()
                prefix=f'{v}_t{tau:.1f}'
                saved[prefix+'_hard']=inverse_grid(voted,r,mode='nearest',outside=0).astype(bool)
                saved[prefix+'_F1']=finish_field(soft,im,r);saved[prefix+'_field']=soft
        dest=folder/f'{i:04d}.npz';np.savez_compressed(dest,**saved);output_hashes[dest.name]=sha(dest);duration.append(time.monotonic()-start)
        if (j+1)%20==0:print(args.split,'predicted',j+1,len(ids),'seconds',round(time.monotonic()-START),flush=True)
    if extractor is not None:extractor.close()
    dump(args.split+'_seal.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),prediction_hashes=output_hashes,inputs=INPUTS,indices=ids,labels_opened=0,protocol_sha256=sha(OUT/'PROTOCOL.md'),seconds=time.monotonic()-START,per_slice_seconds=duration))
    print('SEALED',args.split,flush=True)
else:
    seal=read(OUT/(args.split+'_seal.json'));assert seal['indices']==ids
    for n,h in seal['prediction_hashes'].items():assert sha(folder/n)==h
    # Read only the row byte ranges authorized for this split after prediction seal.
    import common as env
    class Targets:
        def __init__(self):
            p=ROOT/'audit/improve/scoring_masks_224.npy';env.ALLOW_TRAIN_CONTAINER=True
            try:self.f=p.open('rb',buffering=0)
            finally:env.ALLOW_TRAIN_CONTAINER=False
            assert np.lib.format.read_magic(self.f)==(1,0)
            shape,order,dtype=np.lib.format.read_array_header_1_0(self.f);assert shape==(len(records),224,224) and not order and dtype==np.dtype('uint8')
            self.offset=self.f.tell();self.f.seek(0);header=self.f.read(self.offset)
            self.info=dict(header_sha256=hashlib.sha256(header).hexdigest(),rows={},scope=args.split)
            INPUTS['audit/improve/scoring_masks_224.npy']=self.info
        def __getitem__(self,i):
            assert i in ids and records[i]['split']==args.split
            self.f.seek(self.offset+i*224*224);b=self.f.read(224*224);assert len(b)==224*224
            self.info['rows'][str(i)]=dict(sha256=hashlib.sha256(b).hexdigest(),offset=self.offset+i*224*224,patient=records[i]['patient'])
            return np.frombuffer(b,dtype=np.uint8).reshape(224,224).astype(bool)
    targets=Targets();rows={v:[] for v in variants}
    for j,i in enumerate(ids):
        y=targets[i];r=records[i];yb=y&~ndi.binary_erosion(y,structure=np.ones((3,3)))
        with np.load(folder/f'{i:04d}.npz',allow_pickle=False) as a:
            for v in variants:
                p=resize224(a[v]).astype(bool);pb=p&~ndi.binary_erosion(p,structure=np.ones((3,3)));tol=2*r['box'][2]/28*224/512
                if pb.any() and yb.any():
                    bp=float((ndi.distance_transform_edt(~yb)[pb]<=tol).mean());br=float((ndi.distance_transform_edt(~pb)[yb]<=tol).mean());bf=2*bp*br/max(bp+br,1e-12)
                else:bf=0.
                rows[v].append(dict(index=i,patient=r['patient'],boundary_f1=bf,**scores(counts(p,y))))
        if (j+1)%200==0:print(args.split,'scored',j+1,flush=True)
    result={};patients=sorted({records[i]['patient'] for i in ids},key=int)
    for v in variants:
        result[v]=aggregate(rows[v]);result[v]['boundary_patients']={p:float(np.mean([r['boundary_f1'] for r in rows[v] if r['patient']==p])) for p in patients}
        result[v]['boundary_mean']=float(np.mean(list(result[v]['boundary_patients'].values())))
    paired={}
    for v in variants[2:]:
        ref='F1' if v.endswith('_F1') else 'hard';delta={p:{m:100*(result[v]['patients'][p]['pooled'][m]-result[ref]['patients'][p]['pooled'][m]) for m in ['liver_iou','liver_dice']} for p in patients}
        paired[v]=dict(patients=delta,improved=sum(d['liver_iou']>1e-10 for d in delta.values()),mean_delta_iou=float(np.mean([d['liver_iou'] for d in delta.values()])))
    dump(args.split+'_scores.json',dict(producer='run.py score',results=result,paired=paired,labels=args.split+' pixels only for scoring; no fitting or naming',patients=patients,seal_sha256=sha(OUT/(args.split+'_seal.json'))))
    if args.split=='train':
        eligible=[v for v in cue_names if paired[v+'_t0.5_F1']['mean_delta_iou']>=1 and paired[v+'_t0.5_F1']['improved']>=12]
        eligible.sort(key=lambda v:(-paired[v+'_t0.5_F1']['mean_delta_iou'],-paired[v+'_t0.5_F1']['improved'],v))
        dump('decision.json',dict(selected=eligible[0] if eligible else None,passing=eligible,tau=.5,selection_labels='train16 only',validation_labels_opened=0,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    # Five worst slices per primary cue; ground truth shown only after scoring.
    import matplotlib.pyplot as plt
    failure={}
    for cue in cue_names:
        v=cue+'_t0.5_F1';worst=sorted(rows[v],key=lambda r:(r['liver_iou'],r['index']))[:5];fig,axes=plt.subplots(5,5,figsize=(15,15),layout='constrained');details=[]
        for j,s in enumerate(worst):
            i=s['index'];r=records[i];y=targets[i];im=load_image(track(r['image']),cfg)
            with np.load(folder/f'{i:04d}.npz',allow_pickle=False) as a:
                b=resize224(a['F1']).astype(bool);p=resize224(a[v]).astype(bool);g=resize224(inverse_grid(a[cue],r,mode='nearest',outside=8)).astype(int)
                accepted=[]
                for c in range(8):
                    m=a[cue]==c
                    if m.any() and a['original_hard_patch'][m].mean()>=.5:
                        native_m=g==c;accepted.append(dict(cluster=c,liver_pixels=int((native_m&y).sum()),nonliver_pixels=int((native_m&~y).sum())))
                details.append(dict(index=i,patient=r['patient'],iou=s['liver_iou'],baseline_iou=scores(counts(b,y))['liver_iou'],false_positive_delta=int((p&~y).sum()-(b&~y).sum()),accepted_segments=accepted))
                for k,(image,title) in enumerate([(resize224(im),'Input'),(y,'Liver GT'),(g,'Cue IDs'),(b,'Baseline F1'),(p,'Voted F1')]):
                    axes[j,k].imshow(image,cmap='tab10' if k==2 else 'gray',interpolation='nearest');axes[j,k].set_title(f'{i}: {title}');axes[j,k].axis('off')
        fig.savefig(OUT/f'{args.split}_{cue}_worst5.png',dpi=140);plt.close(fig);failure[cue]=details
    dump(args.split+'_failure.json',failure)
    lines=[f'# Gate 1H {args.split} results','', 'Patient-mean pooled224 IoU/Dice; diagnostic train labels for selection only.','', '|Variant|IoU % ± sample SD|Dice %|Boundary F1 %|Global pixel IoU %|Δ IoU points|Patients improved|','|---|---:|---:|---:|---:|---:|---:|']
    for v in variants:
        s=result[v]['patient_summary']['pooled'];z=paired.get(v,{})
        lines.append(f"|{v}|{100*s['liver_iou']['mean']:.4f} ± {100*s['liver_iou']['std']:.4f}|{100*s['liver_dice']['mean']:.4f}|{100*result[v]['boundary_mean']:.4f}|{100*result[v]['globally_pooled']['liver_iou']:.4f}|{z.get('mean_delta_iou','—')}|{z.get('improved','—')}|")
    lines+=['','## Per-patient paired changes','', '|Variant|Patient|IoU delta points|Dice delta points|','|---|---|---:|---:|']
    for v,d in paired.items():
        for p,s in d['patients'].items():lines.append(f"|{v}|{p}|{s['liver_iou']:.4f}|{s['liver_dice']:.4f}|")
    lines+=['','## Evidence','All results: '+args.split+'_scores.json; producer: run.py score. Predictions: '+args.split+'_predictions/; seal: '+args.split+'_seal.json; worst-five slices and segment liver/non-liver crossings: '+args.split+'_failure.json; figures: '+args.split+'_<cue>_worst5.png.', 'Every accepted segment uses its ORIGINAL mean soft probability; even an accepted hard vote may have probability below.5. No global relabeling of K8. The refinement can propagate or remove spill; examine per-slice false_positive_delta for evidence. Binary GT cannot establish which specific other organ a segment crosses (UNVERIFIED).', 'Inputs, source hashes and explicit label-row byte hashes: run_provenance.json (also copied per invocation by launcher). No main pipeline edits or gradient training. Calibration fixed from Gate0; sensitivities never eligible. No unseen external data.']
    (OUT/(args.split+'_REPORT.md')).write_text('\n'.join(lines)+'\n')
    print('SCORED',args.split,{v:paired[v] for v in paired if 't0.5_F1' in v},flush=True)
