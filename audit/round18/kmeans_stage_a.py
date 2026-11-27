"""Round18 global/ROI K extension. All operations image-only."""
from runtime import *
import argparse, math, copy
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['inputs','fit','name','scores']);args=ap.parse_args()
SAMPLE_N=1_000_000;ORGS=('liver','spleen');ARCH=ROOT/'external_data/amos22/amos22.zip'
S16=Path.home()/'stego_scratch/round16_v2'
foldfile=S16/'fold_membership.json';folds=json.loads(foldfile.read_text())['folds']
assert set(sum(folds.values(),[]))==dev
assert sha(S16/'stageA/stageA_manifest.json')=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
seal16=json.loads((S16/'stageA/stageA_manifest.json').read_text())
assert sha(foldfile)==seal16['fold_manifest_sha256']
assert sha(B12/'ALL_DEV_CASES.json')==seal16['feature_manifest_sha256']
whole_manifest=json.loads((B12/'ALL_DEV_CASES.json').read_text())
roi_manifest=json.loads((ROOT/'audit/round17/ROI_EXTRACTION_MANIFEST.json').read_text())
BASE=SCR/'kmeans_v2';BASE.mkdir(exist_ok=True)
atomic_json=write_json;sha_file=sha
def atomic_npy(p,a):
    p=Path(p);gate('save '+str(p));p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f: np.save(f,a,allow_pickle=False)
    os.replace(tmp,p)
def atomic_npz(p,**arrays):
    p=Path(p);gate('save '+str(p));p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f: np.savez(f,**arrays)
    os.replace(tmp,p)
reuse(ROOT/'audit/round16/stageA_support/stageA_run.py',
      ['sample_fold','extract_sample','dist_matrix','read_fit','scores_phase'],globals())
# Use the corrected frozen source's naming implementation, parameterizing only
# the requested folds and K widths. Earlier top-level jobs are never executed.
sys.path.insert(0,str(ROOT/'audit/round16/stageA_v2'))
from frozen_reuse import update_nearest,update_sums,distances,NAMING,REUSED
reuse(ROOT/'audit/round16/stageA_v2/rerun_v2.py',['KWidth','TargetColumn'],globals())
ntree=ast.parse(NAMING.read_text())
scoreloop=next(n for n in ntree.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(key, r)' and ast.unparse(n.iter)=='fit_records.items()')
scorebody=[copy.deepcopy(n) for n in scoreloop.body if not isinstance(n,ast.Expr)]
scorecode=compile(ast.fix_missing_locations(TargetColumn().visit(KWidth().visit(ast.Module(body=scorebody,type_ignores=[])))),str(NAMING),'exec')
class FoldOnly(ast.NodeTransformer):
    def visit_Call(self,node):
        self.generic_visit(node)
        if isinstance(node.func,ast.Name) and node.func.id=='range' and len(node.args)==1 and isinstance(node.args[0],ast.Constant) and node.args[0].value==5:
            return ast.copy_location(ast.Name(id='FIDS',ctx=ast.Load()),node)
        return node
namepath=ROOT/'audit/round16/stageA_v2/rerun_v2.py'
node=next(n for n in ast.parse(namepath.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='name')
exec(compile(ast.fix_missing_locations(ast.Module(body=[FoldOnly().visit(node)],type_ignores=[])),str(namepath),'exec'),globals())
# Score writer also iterates a fixed five folds in source; make one unit resumable.
node=next(n for n in ast.parse((ROOT/'audit/round16/stageA_support/stageA_run.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='scores_phase')
exec(compile(ast.fix_missing_locations(ast.Module(body=[FoldOnly().visit(node)],type_ignores=[])),str(ROOT/'audit/round16/stageA_support/stageA_run.py'),'exec'),globals())
MODEL=None
def model():
    global MODEL
    if MODEL is None:MODEL=make_model()
    return MODEL.net,MODEL.net.full_model
def inputs():
    checks={};metadata=[]
    with zipfile.ZipFile(ARCH) as z:
        for number,row in enumerate(rows,1):
            c=row['case_id'];gate('verify input '+c)
            for filename,h in whole_manifest['cases'][c]['output_sha256'].items():
                assert sha(B12/filename)==h,(c,filename);checks[str(B12/filename)]=h
            assert sha(ROI/(c+'.json'))==roi_manifest['receipts'][c+'.json']
            rm=json.loads((ROI/(c+'.json')).read_text())
            for filename,h in rm['hashes'].items():
                assert sha(ROI/filename)==h,(c,filename);checks[str(ROI/filename)]=h
            om=json.loads((B12/(c+'.json')).read_text());assert rm['z_indices']==om['z_indices'] and rm['image_sha256']==om['image_member_sha256']
            out=BASE/'roi_inputs';out.mkdir(exist_ok=True);receipt=out/(c+'_receipt.json')
            if receipt.exists():
                saved=json.loads(receipt.read_text());assert all(sha(out/n)==h for n,h in saved['files'].items());continue
            for suffix in ['.npy','_body.npy']:
                dst=out/(c+suffix)
                if not dst.exists():dst.symlink_to(ROI/(c+suffix))
                assert dst.resolve()==(ROI/(c+suffix)).resolve()
            vol,ih=load_archive_vol(z,row);assert ih==rm['image_sha256']
            bodypatch=np.load(ROI/(c+'_body.npy'),mmap_mode='r')
            geom=np.zeros((len(rm['z_indices']),784,5),np.float32);xy=np.empty((len(rm['z_indices']),784,2),np.float32)
            yy,xx=np.mgrid[-5:6,-5:6];disk=xx*xx+yy*yy<=25;gy,gx=np.mgrid[:28,:28]
            for si,(zi,rect) in enumerate(zip(rm['z_indices'],rm['rectangles'])):
                hu=vol[zi];body=ndi.binary_fill_holes(largest(ndi.binary_opening(hu>-500,structure=disk),ndi.generate_binary_structure(2,1)))
                y0,x0,y1,x1=rect;h=y1-y0;w=x1-x0
                cx=x0+(gx.ravel()+.5)*w/28-.5;cy=y0+(gy.ravel()+.5)*h/28-.5;xy[si]=np.stack([cx,cy],1)
                computed=F.adaptive_avg_pool2d(torch.from_numpy(body[y0:y1,x0:x1].astype(np.float32))[None,None],(28,28))[0,0].numpy().ravel()>=.5
                assert np.array_equal(computed,bodypatch[si]),(c,zi,'ROI body parity')
                for t in np.flatnonzero(computed):
                    pr,pc=divmod(int(t),28)
                    ya=max(0,int(np.ceil(y0+pr*h/28-.5)));yb=min(512,int(np.ceil(y0+(pr+1)*h/28-.5)))
                    xa=max(0,int(np.ceil(x0+pc*w/28-.5)));xb=min(512,int(np.ceil(x0+(pc+1)*w/28-.5)))
                    pixels=hu[ya:yb,xa:xb][body[ya:yb,xa:xb]];assert len(pixels),(c,zi,t,'empty HU footprint')
                    geom[si,t]=[1,(pc+.5)/28,(pr+.5)/28,pixels.mean(),len(pixels)]
            atomic_npy(out/(c+'_geometry.npy'),geom);atomic_npy(out/(c+'_centres_xy.npy'),xy)
            write_json(out/(c+'.json'),dict(case_id=c,z_indices=rm['z_indices'],rectangles=rm['rectangles'],image_member_sha256=ih,labels_opened=0))
            files={c+s:sha(out/(c+s)) for s in ['.json','_geometry.npy','_centres_xy.npy','.npy','_body.npy']}
            write_json(receipt,dict(case=c,files=files,source_receipt_sha256=sha(ROI/(c+'.json')),labels_opened=0))
            print('INPUTS',number,128,c,flush=True)
    write_json(BASE/'INPUT_VERIFICATION.json',dict(input_sha256=checks,fold_sha256=sha(foldfile),labels_opened=0,script_sha256=sha(Path(__file__))))
def fit_all():
    global CACHE,OUT,KS
    verification=json.loads((BASE/'INPUT_VERIFICATION.json').read_text())
    for family,cache,ks in [('global',B12,(24,32,48)),('roi',BASE/'roi_inputs',(16,32))]:
        CACHE=cache;OUT=BASE/family;KS=ks
        for fid in range(5):
            gate('sample '+family+' '+str(fid));train=dev-set(folds[str(fid)])
            seed,chosen,sizes,total=sample_fold(rows,train,fid);fd=OUT/'fits'/f'fold_{fid}';fd.mkdir(parents=True,exist_ok=True)
            samplepath=fd/'sample_flat_patch_ids.npy'
            if samplepath.exists():assert np.array_equal(np.load(samplepath),chosen)
            else:atomic_npy(samplepath,chosen)
            if family=='global':assert np.array_equal(chosen,np.load(S16/'stageA/fits'/f'fold_{fid}'/'sample_flat_patch_ids.npy'))
            sample=extract_sample(rows,train,chosen,total)
            for k in ks:
                gate(f'fit {family} fold{fid} K{k}');record=fd/f'K{k}_fit.json';cp=fd/f'K{k}_centers.npy'
                if record.exists():
                    saved=json.loads(record.read_text());assert sha(cp)==saved['centers_sha256'];print('SKIP_FIT',family,fid,k,flush=True);continue
                started=time.monotonic()
                # Work on an independent copy so a resumed K sees the exact same
                # sample bytes; sklearn's subtract/add-mean roundtrip must not
                # make later fits depend on which units were skipped.
                working=sample.copy()
                with threadpool_limits(limits=2):
                    km=KMeans(n_clusters=k,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',init='k-means++',random_state=seed,copy_x=False).fit(working)
                elapsed=time.monotonic()-started;cent=km.cluster_centers_.astype(np.float32);atomic_npy(cp,cent)
                gaps=np.empty(SAMPLE_N,np.float32)
                for st in range(0,SAMPLE_N,50000):
                    d=dist_matrix(working[st:st+50000],cent);two=np.partition(d,1,axis=1)[:,:2];gaps[st:st+len(d)]=two[:,1]-two[:,0]
                temperature=max(float(np.median(gaps))/math.log(4),1e-6)
                write_json(record,dict(family=family,fold=fid,K=k,train_ids=sorted(train),heldout_ids=sorted(folds[str(fid)]),
                    sample_seed=seed,sample_patches=SAMPLE_N,sample_ids_sha256=sha(samplepath),centers_sha256=sha(cp),
                    temperature=temperature,temperature_rule='median fit-sample nearest squared-distance gap / log(4), floor1e-6',
                    fit_seconds=elapsed,iterations=int(km.n_iter_),kmeans=km.get_params(),labels_opened=0))
                print('FIT',family,fid,k,'seconds',elapsed,flush=True)
                del working,km
            del sample,chosen
    write_json(BASE/'FIT_ACCESS.json',audit_receipt())
def name_or_scores():
    global CACHE,OUT,KS,FIDS
    for family,cache,ks in [('global',B12,(24,32,48)),('roi',BASE/'roi_inputs',(16,32))]:
        CACHE=cache;OUT=BASE/family
        for fid in range(5):
            for k in ks:
                FIDS=[fid];KS=(k,);npth=OUT/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json'
                done=npth.with_name('UNIT_RECEIPT.json')
                if args.phase=='name':
                    if done.exists():
                        x=json.loads(done.read_text());assert all(sha(npth.parent/p)==h for p,h in x['files'].items());print('SKIP_NAME',family,fid,k,flush=True);continue
                    name(rows,folds)
                    files={p.name:sha(p) for p in npth.parent.iterdir() if p.is_file() and p.name!='UNIT_RECEIPT.json'}
                    write_json(done,dict(files=files,labels_opened=0,source_name_sha256=sha(namepath),script_sha256=sha(Path(__file__))))
                else:
                    assert done.exists();x=json.loads(done.read_text());assert sha(npth)==x['files']['naming.json']
                    scores_phase(rows,folds)
    write_json(BASE/(args.phase.upper()+'_ACCESS.json'),audit_receipt())
if args.phase=='inputs':inputs()
elif args.phase=='fit':fit_all()
else:name_or_scores()
