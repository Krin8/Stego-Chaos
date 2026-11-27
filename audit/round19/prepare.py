from runtime import *
import rendering, argparse
ap=argparse.ArgumentParser();ap.add_argument('--timing-only',action='store_true');args=ap.parse_args()
SCALES=[.25,.35,.5,.70,1.]
OUT=SCR/'candidates_v2';OUT.mkdir(exist_ok=True)
model=make_model();model.text('CT')
def imwin(hu):return np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
def maps(inp,scales):
    out=np.empty((len(scales),56,56,2),np.float32);pad=F.pad(inp,(0,8,0,8),mode='reflect')
    for dy,dx in [(0,0),(0,8),(8,0),(8,8)]:
        f=model.extract(pad[:,:,dy:dy+448,dx:dx+448])
        for si,s in enumerate(scales):out[si,dy//8::2,dx//8::2]=model.probability(f,'CT',scale_factor=s)[0,:,:2].reshape(28,28,2)
    return out
with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z:
    row=rows[0];gate('timing image');v,ih=load_archive_vol(z,row)
    start=time.monotonic()
    for hu in v[:20]:
        gate('timing slice');im=imwin(hu);box,_=body_box(im);p=maps(image_tensor(crop_image(im,box),448)[None],[.5])[0]
        for o in range(2):rendering.post_guided(rendering.field(p[...,o],im,box,'whole',True),.3)
    sec=time.monotonic()-start;projection=sec/20*20186/3600
    write_json(AUDIT/'TIMING.json',dict(seconds=sec,slices=20,projected_all_slice_hours=projection,total_slices=20186,labels_opened=0,script_sha256=sha(Path(__file__))))
    print('TIMING',sec,'projected_hours',projection,flush=True)
    if projection>6:raise RuntimeError('STOP projection exceeds 6 hours')
    if args.timing_only:sys.exit(0)
    units={}
    for i,row in enumerate(rows):
        c=row['case_id'];gate(c);p=OUT/(c+'.npy');receipt=OUT/(c+'.json')
        if receipt.exists():
            rec=json.loads(receipt.read_text());assert sha(p)==rec['sha256'];units[c]=sha(receipt);continue
        v,ih=load_archive_vol(z,row);meta=json.loads((B12/(c+'.json')).read_text());assert ih==meta['image_member_sha256']
        acc=[]
        for j,zi in enumerate(meta['z_indices']):
            gate(c+' slice '+str(zi));im=imwin(v[zi]);box,_=body_box(im);assert box==meta['boxes'][j]
            acc.append(maps(image_tensor(crop_image(im,box),448)[None],SCALES))
        arr=np.stack(acc,axis=1);tmp=p.with_suffix('.partial')
        with tmp.open('wb') as f:np.save(f,arr)
        os.replace(tmp,p)
        units[c]=write_json(receipt,dict(case=c,sha256=sha(p),image_sha256=ih,z_indices=meta['z_indices'],boxes=meta['boxes'],scales=SCALES,script_sha256=sha(Path(__file__))))
        print('CANDIDATE',i+1,128,c,flush=True)
    m=dict(units=units,labels_opened=0,TEST=0,MRI=0,folds=json.loads((ROOT/'audit/round18/STAGE_A_MANIFEST.json').read_text())['folds'],declaration_sha256=sha(AUDIT/'DECLARED.md'),script_sha256=sha(Path(__file__)),runtime_sha256=sha(AUDIT/'runtime.py'),rendering_sha256=sha(AUDIT/'rendering.py'),sources=SOURCES)
    h=write_json(AUDIT/'CANDIDATE_MANIFEST_V2.json',m);(AUDIT/'CANDIDATE_MANIFEST_V2.sha256').write_text(h+'\n');print('SEALED',h,flush=True)
