"""Label-free frozen N1 cluster naming from sealed top-200 crop embeddings."""
from __future__ import annotations
import hashlib, json, shutil, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
AUD=ROOT/'audit/round24'
SCR=Path.home()/'stego_scratch/round24'
EMB=SCR/'n1_image_embeddings'
CAND=SCR/'n1_candidates'
MAPS=SCR/'candidate_cluster_maps'
DECLS={
 'DECLARED.md':'c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037',
 'DECLARED_AMENDMENT_1.md':'c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b',
 'DECLARED_ADDENDUM_2.md':'571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142',
 'DECLARED_ADDENDUM_3.md':'590a7e7d31d360e5b6e71a157e172dc7073886c19e49bfd938cf65a35431f21a',
 'DECLARED_ADDENDUM_4.md':'ac169a5e268f28f15744d67b5580eedea937ecd33ee16061bf73253a0fae6e63'}
SNAPS=(0,100,200,300,500,1000)
KS=(16,32,48)
PROMPT_CONTRACT=ROOT/'audit/round16/stageA_sealed/naming/prompt_contract.json'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def canon_sha(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def check_gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 session=json.loads((SCR/'round24_session.json').read_text())
 elapsed=(time.time()-session['start_epoch'])/3600
 with (AUD/'RUN24_FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps({'unit':'N1 cluster naming '+unit,'free_GiB':free,'elapsed_wall_hours':elapsed,'utc_epoch':time.time(),'labels_opened':0})+'\n')
 if free<15:raise RuntimeError(f'STOP below 15 GiB before {unit}: {free:.3f}')
 if elapsed>=48:raise RuntimeError(f'STOP at 48-hour cap before {unit}: {elapsed:.3f} h')
 for name,h in DECLS.items():
  if sha(AUD/name)!=h:raise RuntimeError('declaration hash changed: '+name)

def main():
 em=AUD/'N1_IMAGE_EMBEDDINGS_PARTIAL_MANIFEST.json'
 if sha(em)!=(AUD/'N1_IMAGE_EMBEDDINGS_PARTIAL_MANIFEST.sha256').read_text().split()[0]:raise RuntimeError('embedding manifest sidecar mismatch')
 ev=json.loads((AUD/'N1_IMAGE_EMBEDDINGS_VERIFICATION.json').read_text())
 if ev.get('status')!='PASS' or ev.get('units_verified')!=10:raise RuntimeError('embedding verification not passed')
 tm=AUD/'N1_TEXT_VECTOR_RECOVERY.json'
 tr=json.loads(tm.read_text())
 if tr.get('standard_vectors_bitwise_equal') is not True or sha(AUD/'N1_TEXT_VECTORS.npy')!=tr.get('vectors_npy_sha256'):
  raise RuntimeError('exact frozen text vectors unavailable or hash mismatch')
 text=np.load(AUD/'N1_TEXT_VECTORS.npy',allow_pickle=False)
 if text.shape!=(16,512):raise RuntimeError('wrong recovered text vector shape')
 prompts=json.loads(PROMPT_CONTRACT.read_text())
 if sha(PROMPT_CONTRACT)!=tr['prompt_contract_sha256']:raise RuntimeError('prompt contract hash mismatch')
 words=prompts['words']
 if len(words)!=15:raise RuntimeError('unexpected vocabulary size')
 embedding_manifest=json.loads(em.read_text())
 candidate_manifest=json.loads((AUD/'N1_CANDIDATES_PARTIAL_MANIFEST.json').read_text())
 out=[]
 for fold in range(5):
  for arm in ('W','R'):
   tag=f'fold_{fold}_{arm}';check_gate(tag)
   ep=EMB/f'{tag}.npz'; cp=CAND/f'{tag}.npz'
   eu=next(x for x in embedding_manifest['units'] if x['unit']==tag)
   cu=next(x for x in candidate_manifest['units'] if x['fold']==fold and x['arm']==arm)
   if sha(ep)!=eu['sha256'] or sha(cp)!=cu['candidate_npz_sha256']:raise RuntimeError('unit data hash mismatch '+tag)
   er=json.loads((EMB/f'{tag}.json').read_text())
   if er.get('labels_opened')!=0 or er.get('candidate_npz_sha256')!=cu['candidate_npz_sha256']:
    raise RuntimeError('unit provenance mismatch '+tag)
   with np.load(ep,allow_pickle=False) as e:
    g=e['global_image_index'].astype(np.int64); p=e['patch_index'].astype(np.int64); X=e['image_embeddings']
    key=g*784+p; order=np.argsort(key); key=key[order]; X=X[order]
    if np.any(key[1:]<=key[:-1]):raise RuntimeError('duplicate crop key '+tag)
    with np.load(cp,allow_pickle=False) as c:
     for snap in SNAPS:
      for k in KS:
       stem=f'b{snap:04d}_K{k}'
       gi=c[stem+'_global_image_index'].astype(np.int64);pi=c[stem+'_patch_index'].astype(np.int64)
       ix=np.searchsorted(key,(gi*784+pi).ravel())
       if np.any(ix>=len(key)) or not np.array_equal(key[ix],(gi*784+pi).ravel()):raise RuntimeError(f'crop embedding missing for {tag} {stem}')
       means=X[ix].reshape(k,200,512).mean(axis=1)
       norms=np.linalg.norm(means,axis=1,keepdims=True)
       means=means/np.maximum(norms,1e-12)
       sim=means@text.T
       sd=sim.std(axis=0,ddof=0)
       z=np.divide(sim-sim.mean(axis=0,keepdims=True),sd[None,:],out=np.zeros_like(sim),where=sd[None,:]>0)
       liver_scores=z[:,0]; spleen_scores=z[:,15]
       liver=int(np.argmax(liver_scores)); spleen=int(np.argmax(spleen_scores))
       rankings=[]
       for ci in range(k):
        prompt_order=sorted(range(15),key=lambda j:(-float(z[ci,j]),j))
        raw_order=sorted(range(15),key=lambda j:(-float(sim[ci,j]),j))
        rankings.append({'cluster':ci,
          'top_prompt':words[prompt_order[0]],'top3_prompt_z':[{'prompt':words[j],'z':float(z[ci,j])} for j in prompt_order[:3]],
          'top_prompt_z_margin':float(z[ci,prompt_order[0]]-z[ci,prompt_order[1]]),
          'raw_top_prompt':words[raw_order[0]],'raw_cosine_margin':float(sim[ci,raw_order[0]]-sim[ci,raw_order[1]])})
       out.append({'fold':fold,'feature_arm':arm,'snapshot':snap,'K':k,
        'N1_liver_cluster':liver,'N1_liver_margin_z':float(np.sort(liver_scores)[-1]-np.sort(liver_scores)[-2]),
        'N1_spleen_cluster_exact_override':spleen,'N1_spleen_margin_z':float(np.sort(spleen_scores)[-1]-np.sort(spleen_scores)[-2]),
        'cross_prompt_cluster_ranking':rankings,
        'text_cosines':sim.tolist(),'text_z_scores':z.tolist(),
        'image_crop_manifest_unit':tag,'candidate_manifest_fold_arm':tag})
   print('N1_RANKING_UNIT_DONE',tag,'records',len(out),'free_GiB',round(shutil.disk_usage(SCR).free/2**30,2),flush=True)
 manifest={'schema':'Round24 frozen N1 naming from exact top200 crop embeddings; image-only; not StageA global seal',
  'records':out,'record_count':len(out),'folds':5,'arms':['W','R'],'snapshots':list(SNAPS),'K_values':list(KS),
  'prompt_contract_sha256':sha(PROMPT_CONTRACT),'exact_text_vectors_sha256':sha(AUD/'N1_TEXT_VECTORS.npy'),
  'text_vector_recovery_sha256':sha(tm),'candidate_manifest_sha256':sha(AUD/'N1_CANDIDATES_PARTIAL_MANIFEST.json'),
  'image_embedding_manifest_sha256':sha(em),'labels_opened':0,'test_features_opened':0,'mri_opened':0}
 p=AUD/'N1_RANKINGS.json'; p.write_text(json.dumps(manifest,sort_keys=True,separators=(',',':'))+'\n')
 (AUD/'N1_RANKINGS.sha256').write_text(sha(p)+'  '+p.name+'\n')
 print('N1_RANKINGS_SEALED',sha(p),'records',len(out),'labels_opened',0)

if __name__=='__main__':main()
