from runtime import *
import rendering as render
V=Path.home()/'stego_scratch/round16_v2/stageA'
assert sha(V/'stageA_manifest.json')=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
seal=json.loads((V/'stageA_manifest.json').read_text())
def verify(p):assert sha(p)==seal['outputs_sha256'][str(p.relative_to(V))]
reg=V/'regression/sample_list.json';verify(reg);samples=json.loads(reg.read_text())
checks=[];by={r['case_id']:r for r in rows}
with zipfile.ZipFile(ROOT/'external_data/amos22/amos22.zip') as z:
    for sm in samples['samples']:
        c=sm['case_id'];gate('render parity '+c);vol,ih=load_archive_vol(z,by[c]);mm=json.loads((B12/(c+'.json')).read_text());assert ih==mm['image_member_sha256']
        im=np.rint(normalize_pixels(vol[sm['z_index']],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
        for k in samples['K']:
            p=V/'scores'/f"fold_{sm['fold']}"/f'K{k}'/(c+'.npz');verify(p)
            with np.load(p) as ar:
                for org in ['liver','spleen']:
                    f=render.field(ar[org+'_soft'][sm['slice_row']],im,mm['boxes'][sm['slice_row']])
                    for t in samples['thresholds']:
                        p=V/'regression'/f"fold_{sm['fold']}_{c}_z{sm['z_index']}_K{k}_{org}_thr{t:.2f}.npy";verify(p)
                        diff=int(np.count_nonzero(render.post_guided(f,t)!=np.load(p)));checks.append(dict(file=str(p),different_pixels=diff));assert diff==0
rng=np.random.default_rng(20261112);synthetic=[]
for side in [99,448,530]:
    y,x=-9,13;g=rng.random((56,56),dtype=np.float32)
    a=render.inverse_shift(g,{'box':[y,x,side],'shape':[512,512]},448)
    b=render.inverse_rect(g,[y,x,y+side,x+side],True)
    delta=float(np.max(np.abs(a-b)));assert delta==0
    synthetic.append(dict(test='rectangular inverse reduces to frozen square inverse',side=side,max_abs=delta))
for t in [.5,.4,.3,.25,.2,.15,.1]:assert not render.post_guided(np.zeros((512,512),np.float32),t).any()
result=dict(frozen_regression_masks=len(checks),maximum_pixel_difference=max(c['different_pixels'] for c in checks),checks=checks,synthetic=synthetic,
            rendering_sha256=sha(AUDIT/'rendering.py'),script_sha256=sha(Path(__file__)),labels_opened=0)
write_json(AUDIT/'RENDERING_PARITY.json',result);print('RENDERING_PARITY_PASS',len(checks),flush=True)
