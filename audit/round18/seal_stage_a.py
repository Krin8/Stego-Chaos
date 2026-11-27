"""Verify every required Stage A unit before writing the global image-only seal."""
from runtime import *
KM=SCR/'kmeans_v2';DENSE=SCR/'dense_v2'
out=SCR/'STAGE_A_MANIFEST.json'
assert not out.exists(),'Global Stage A seal already exists; verify rather than overwrite'
hashes={};names=[];score_count=0
def bind(p,expected=None):
    gate('seal '+str(p));h=sha(p)
    if expected is not None:assert h==expected,str(p)
    hashes[str(p)]=h;return h
assert sha(ROOT/'audit/round9/FROZEN_V31.json')=='4fbf6d0dfe27c087c9d8facebbe37bf5ed4e3705493936173412f87e1f002edc'
parity=json.loads((AUDIT/'RENDERING_PARITY.json').read_text())
assert parity['frozen_regression_masks']==90 and parity['maximum_pixel_difference']==0
bind(AUDIT/'rendering.py',parity['rendering_sha256']);bind(AUDIT/'RENDERING_PARITY.json')
iv=json.loads((KM/'INPUT_VERIFICATION.json').read_text())
for p,h in iv['input_sha256'].items():bind(Path(p),h)
bind(KM/'INPUT_VERIFICATION.json')
foldpath=Path.home()/'stego_scratch/round16_v2/fold_membership.json';bind(foldpath,iv['fold_sha256'])
folds=json.loads(foldpath.read_text())['folds']
for family,ks in [('global',[24,32,48]),('roi',[16,32])]:
    for fid in range(5):
        train=dev-set(folds[str(fid)])
        for k in ks:
            fit=KM/family/'fits'/f'fold_{fid}'/f'K{k}_fit.json';fr=json.loads(fit.read_text())
            assert set(fr['train_ids'])==train and set(fr['heldout_ids'])==set(folds[str(fid)])
            bind(fit);bind(fit.with_name(f'K{k}_centers.npy'),fr['centers_sha256']);bind(fit.with_name('sample_flat_patch_ids.npy'),fr['sample_ids_sha256'])
            nd=KM/family/'naming'/f'fold_{fid}'/f'K{k}';receipt=json.loads((nd/'UNIT_RECEIPT.json').read_text())
            for rel,h in receipt['files'].items():bind(nd/rel,h)
            bind(nd/'UNIT_RECEIPT.json');nr=json.loads((nd/'naming.json').read_text())
            assert set(nr['train_ids'])==train and set(nr['heldout_ids'])==set(folds[str(fid)])
            assert nr['centers_sha256']==fr['centers_sha256']
            names.append(dict(family=family,fold=fid,K=k,N1=nr['N1'],N2=nr['N2'],N3=nr['N3'],temperature=fr['temperature'],fit_seconds=fr['fit_seconds']))
            for c in sorted(dev):
                p=KM/family/'scores'/f'fold_{fid}'/f'K{k}'/(c+'.npz');info=json.loads(p.with_suffix('.json').read_text())
                assert info['case_id']==c and info['fold']==fid and info['K']==k and info['labels_opened']==0
                assert info['centers_sha256']==fr['centers_sha256'] and info['naming_sha256']==sha(nd/'naming.json')
                bind(p,info['sha256']);bind(p.with_suffix('.json'));score_count+=1
assert score_count==3200
for c in sorted(dev):
    p=KM/'roi_inputs'/(c+'_receipt.json');rr=json.loads(p.read_text());bind(p)
    for rel,h in rr['files'].items():bind(p.parent/rel,h)
dm=json.loads((DENSE/'MANIFEST.json').read_text());assert dm['cases']==128 and dm['slices']==6768 and dm['labels_opened']==0
bind(DENSE/'MANIFEST.json');bind(DENSE/'CT_ensemble_embeddings.npy',dm['embeddings_sha256'])
frozen_text=ROOT/'audit/round9/amended/CT_448/ensemble_text.npy'
assert sha(frozen_text)=='8277b85c4bc6d78e1ee6e69bf33d578bf14090839ab142b78b60b700eb699c1d'
assert np.array_equal(np.load(DENSE/'CT_ensemble_embeddings.npy',allow_pickle=False),np.load(frozen_text,allow_pickle=False))
bind(frozen_text,'8277b85c4bc6d78e1ee6e69bf33d578bf14090839ab142b78b60b700eb699c1d')
bind(AUDIT/'prepare_dense_v2.py',dm['script_sha256']);bind(AUDIT/'runtime.py',dm['runtime_sha256'])
for c in sorted(dev):
    p=DENSE/'receipts'/(c+'.json');bind(p,dm['receipts'][p.name]);rr=json.loads(p.read_text())
    assert rr['labels_opened']==0
    for rel,h in rr['files'].items():bind(DENSE/rel,h)
    bind(OLD/'whole'/(c+'.npy'),rr['whole_feature_sha256'])
for p in [AUDIT/'DECLARED.md',AUDIT/'DECLARED_CORRECTION_1.md',AUDIT/'IMPLEMENTATION_DETAILS.md',AUDIT/'kmeans_stage_a.py',AUDIT/'run_kmeans_queue.py',Path(__file__),ROOT/'audit/round9/FROZEN_V31.md',ROOT/'audit/round9/FROZEN_V31.json']:bind(p)
for p,h in dm['sources'].items():bind(Path(p),h)
queue=json.loads((SCR/'KMEANS_QUEUE.json').read_text())
assert [r['phase'] for r in queue['phases']]==['fit','name','scores'] and all(r['returncode']==0 for r in queue['phases'])
for p,h in queue['sources'].items():bind(Path(p),h)
for p in [SCR/'KMEANS_QUEUE.json',SCR/'kmeans_v2/INPUT_VERIFICATION.json',
          SCR/'kmeans_v2/FIT_ACCESS.json',SCR/'kmeans_v2/NAME_ACCESS.json',SCR/'kmeans_v2/SCORES_ACCESS.json',
          AUDIT/'COMMANDS.jsonl']:
    if p.exists():bind(p)
ledger=dict(stage='A',DEV_label_opens=0,TEST_label_opens=0,MRI_label_opens=0,TEST_feature_opens=0,
            allowed_image_members=sorted(allowed),access_receipts=[str(DENSE/'MANIFEST.json'),str(KM/'FIT_ACCESS.json'),str(KM/'NAME_ACCESS.json'),str(KM/'SCORES_ACCESS.json')])
write_json(AUDIT/'STAGE_A_LABEL_USE_LEDGER.json',ledger);bind(AUDIT/'STAGE_A_LABEL_USE_LEDGER.json')
write_json(AUDIT/'STAGE_A_NAMING.json',dict(fits=names,labels_opened=0));bind(AUDIT/'STAGE_A_NAMING.json')
manifest=dict(stage='Round18 complete image-only Stage A',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    files=hashes,folds=folds,DEV_cases=sorted(dev),sampled_slices=6768,kmeans_fits=25,kmeans_score_units=score_count,
    dense_arms=['D1','D1-shift','D2','D2-shift'],dense_scales=[.5,1.,2.],organs=['liver','spleen'],labels_opened=0,
    superseded_ROI_cache=str(OLD/'roi'),superseded_cache_used=False,
    free_GiB=gate('global seal'),hash_exclusions='manifest itself, its sidecar, logs and incomplete .partial units')
h=write_json(out,manifest);(SCR/'STAGE_A_MANIFEST.sha256').write_text(h+'  STAGE_A_MANIFEST.json\n')
# Independent second read of the complete binding table.
for p,expected in hashes.items():assert sha(p)==expected,p
write_json(AUDIT/'STAGE_A_MANIFEST.json',manifest)
(AUDIT/'STAGE_A_MANIFEST.sha256').write_text(h+'  STAGE_A_MANIFEST.json\n')
write_json(AUDIT/'STAGE_A_SEAL_VERIFIED.json',dict(manifest_sha256=h,files_verified=len(hashes),labels_opened=0))
print('GLOBAL_STAGE_A_SEALED_AND_VERIFIED',h,flush=True)
