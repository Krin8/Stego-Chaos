"""One final frozen validation experiment, strictly conditional on train gate."""
from common import *
from src_eagle.utils import setup,labels_closed,resolve_path
from src_eagle.modules import EagleHead
from src_eagle.backbone import KeyExtractor
from src_eagle.data import CTImages
import src_eagle.fit_clusters as fitting
from src2.clustering import fields
from src2.preprocessing import load_image,inverse_grid,resize224
from src2.postprocessing import refine
from src2.metrics import counts,scores,aggregate
import common as audit_environment


def main():
    decision=read(OUT/'decision.json')
    assert decision['selected'] in decision['passing'] and decision['selected_seed']==0 and decision['selected_batch']==1000
    arm=decision['selected'];out=OUT/'final_validation'
    if out.exists():raise FileExistsError('Single final evaluation already started; no automatic rerun')
    out.mkdir()
    checkpoint=track(OUT/f'{arm}_seed0/batch1000.pt')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True);cfg=state['config']
    assert state['batch']==1000 and state['labels_read'] is False and cfg['seed']==0
    seal=read(OUT/'protocol_seal.json')
    for p,h in seal['files'].items():assert sha(ROOT/p)==h,(p,'changed after protocol seal')
    frozen=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision_sha256=sha(OUT/'decision.json'),
        checkpoint_sha256=sha(checkpoint),config=cfg,script_sha256=sha(Path(__file__)),protocol_sha256=sha(OUT/'PROTOCOL.md'),
        selection='Predeclared train-only gate and tie-break; seed0 batch1000',labels_opened=False)
    dump('final_validation/frozen_contract.json',frozen)
    setup(cfg)
    def load_selected(c,p):
        assert c==cfg and Path(p).resolve()==checkpoint
        model=EagleHead(c).eval().requires_grad_(False)
        model.load_state_dict(state['state_dict'],strict=True)
        return model.to(c['eagle']['device'])
    # The exact upstream adapter fitting routine is reused; only its final-budget
    # loader assertion is replaced with the predeclared selected batch1000 contract.
    fitting.load_head=load_selected
    with labels_closed():
        data=CTImages(cfg)
        for i in data.indices('train'):
            track(data.records[i]['image']);track(data.records[i]['dicom'])
        fitting.fit(cfg,checkpoint,out/'fit')
        fitted=read(out/'fit/fit.json');centers=array(out/'fit/centers.npy')
        ids=data.indices('val')
        assert len(ids)==472 and {data.records[i]['patient'] for i in ids}=={'5','6','8','30'}
        assert set(fitted['train_ids']).isdisjoint(data.records[i]['sample_id'] for i in ids)
        for i in ids:track(data.records[i]['image'])
        head=load_selected(cfg,checkpoint);extractor=KeyExtractor(cfg,cfg['eagle']['device'])
        raw=np.lib.format.open_memmap(out/'raw_clusters.npy',mode='w+',dtype=np.uint8,shape=(472,28,28))
        hard=np.lib.format.open_memmap(out/'N2_hard.npy',mode='w+',dtype=np.uint8,shape=(472,512,512))
        final=np.lib.format.open_memmap(out/'N2_refined.npy',mode='w+',dtype=np.uint8,shape=hard.shape)
        selected=fitted['naming']['selected_cluster'];size=cfg['inference']['batch_size']
        with torch.no_grad():
            for st in range(0,len(ids),size):
                rows=ids[st:st+size]
                z=head.embed(extractor(data.batch(rows))).permute(0,2,3,1).cpu().numpy()
                for offset,i in enumerate(rows):
                    j=st+offset;r=data.records[i]
                    assignment,field=fields(z[offset],centers,fitted['temperature'],selected)
                    raw[j]=assignment
                    hard[j]=inverse_grid(assignment,r,mode='nearest',outside=8)==selected if selected is not None else False
                    final[j]=refine(field,load_image(resolve_path(cfg,r['image']),cfg),r,cfg)
                print('Frozen val predictions',st+len(rows),'/472',flush=True)
        extractor.close()
        for a in [raw,hard,final]:a.flush()
        manifest=dict(sealed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),labels_read=False,
            indices=ids,selected_cluster=selected,checkpoint_sha256=sha(checkpoint),fit_sha256=sha(out/'fit/fit.json'),
            outputs={p.name:sha(p) for p in [out/'raw_clusters.npy',out/'N2_hard.npy',out/'N2_refined.npy']})
        dump('final_validation/prediction_manifest.json',manifest)
    # Only here, after the complete prediction seal, permit explicit validation
    # row reads for the one scoring pass. Never use any mapping based on labels.
    path=ROOT/'audit/improve/scoring_masks_native.npy'
    audit_environment.ALLOW_TRAIN_CONTAINER=True
    try:stream=path.open('rb',buffering=0)
    finally:audit_environment.ALLOW_TRAIN_CONTAINER=False
    assert np.lib.format.read_magic(stream)==(1,0)
    shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    assert shape==(2341,512,512) and dtype==np.uint8 and not fortran
    offset=stream.tell();row_bytes=512*512
    result={name:{str(scale):[] for scale in [512,224]} for name in ['hard','refined']}
    ledger=[]
    for j,i in enumerate(ids):
        assert i>=1869 and data.records[i]['split']=='val'
        stream.seek(offset+i*row_bytes);raw_label=stream.read(row_bytes);assert len(raw_label)==row_bytes
        y=np.frombuffer(raw_label,dtype=np.uint8).reshape(512,512)==1
        ledger.append(dict(index=i,patient=data.records[i]['patient'],offset=offset+i*row_bytes,bytes=row_bytes,sha256=hashlib.sha256(raw_label).hexdigest()))
        for name,pred in [('hard',hard[j]),('refined',final[j])]:
            for scale in [512,224]:
                p,t=(pred,y) if scale==512 else (resize224(pred),resize224(y))
                result[name][str(scale)].append(dict(index=i,patient=data.records[i]['patient'],**scores(counts(p,t))))
    stream.close()
    for name in result:
        for scale in result[name]:result[name][scale]=aggregate(result[name][scale])
    metrics=dict(units='fractions',results=result,selected_cluster=selected,arm=arm,seed=0,batch=1000,
        label_use='One frozen validation scoring pass, all472 slices, after prediction seal; no label-based naming or subsequent selection.',
        prediction_manifest_sha256=sha(out/'prediction_manifest.json'),development_result=True)
    dump('final_validation/metrics.json',metrics);dump('final_validation/label_use_ledger.json',ledger)
    print(json.dumps({n:100*result[n]['512']['patient_summary']['pooled']['liver_iou']['mean'] for n in result},indent=2))


if __name__=='__main__':main()
