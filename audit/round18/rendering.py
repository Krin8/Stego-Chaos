"""Frozen F1 rendering; rectangular inverse is confined to the declared ROI."""
import ast
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
ROOT=Path(__file__).resolve().parents[2]
def reuse(path,names):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),globals())
reuse(ROOT/'audit/final_pipeline_n3/segment_ct.py',['inverse_grid','guided','largest'])
reuse(ROOT/'audit/round9/v31.py',['inverse_shift'])
reuse(ROOT/'audit/round16/stageA_support/stageA_run.py',['render_f1'])
# Reuse the frozen morphology after the identical guided field, computed once
# across the threshold grid. No threshold or filter change.
path=ROOT/'audit/round16/stageA_support/stageA_run.py'
node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='render_f1')
post=ast.FunctionDef(name='post_guided',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='field'),ast.arg(arg='thr')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=node.body[2:],decorator_list=[])
class FieldReuse(ast.NodeTransformer):
    def visit_Call(self,n):
        if isinstance(n.func,ast.Name) and n.func.id=='guided':return ast.copy_location(ast.Name(id='field',ctx=ast.Load()),n)
        return self.generic_visit(n)
exec(compile(ast.fix_missing_locations(ast.Module(body=[FieldReuse().visit(post)],type_ignores=[])),str(path),'exec'),globals())
def inverse_rect(grid,rect,shifted=False,shape=(512,512)):
    y,x,b,r=rect;h=b-y;w=r-x;t=torch.as_tensor(np.array(grid,dtype=np.float32))[None,None]
    if shifted:
        def axis(size,n):
            q=(torch.arange(size,dtype=torch.float32)+.5)*(448/size)-.5
            idx=(q-7.5)/8
            return 2*(idx+.5)/n-1
        yy,xx=torch.meshgrid(axis(h,grid.shape[0]),axis(w,grid.shape[1]),indexing='ij')
        coords=torch.stack([xx,yy],-1)[None]
        a=F.grid_sample(t,coords,mode='bilinear',padding_mode='border',align_corners=False)[0,0].numpy()
    else:a=F.interpolate(t,size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
    out=np.zeros(shape,np.float32);ya,xa,yb,xb=max(0,y),max(0,x),min(shape[0],b),min(shape[1],r)
    if yb>ya and xb>xa:out[ya:yb,xa:xb]=a[ya-y:yb-y,xa-x:xb-x]
    return out
def field(grid,window,box,family='whole',shifted=False):
    if family=='roi':native=inverse_rect(grid,box,shifted,window.shape)
    elif shifted:native=inverse_shift(grid,{'box':box,'shape':list(window.shape)},448)
    else:native=inverse_grid(grid,{'box':box,'shape':list(window.shape)},mode='bilinear',outside=0)
    return guided(window,native)
