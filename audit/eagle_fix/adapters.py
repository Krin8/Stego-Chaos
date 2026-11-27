"""Two isolated, pre-declared edits; original source stays immutable."""
import ast
from pathlib import Path
import torch
from src_eagle import loss as original
from src_eagle.reference import CorrespondenceLoss, _ns


def install(cfg, arm, calibration):
    if arm not in ('control','color','negative','combined'):
        raise ValueError(arm)
    original.eigen_cues = BASE_EIGEN
    if arm in ('color','combined'):
        tree=ast.parse(Path(original.__file__).read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='eigen_cues')
        edits=0
        for node in ast.walk(fn):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='pixels' for t in node.targets):
                assert ast.unparse(node.value)=='(rgb / 255.0).reshape(b, -1, 3)'
                node.value=ast.parse('((rgb * rgb.new_tensor(CHANNEL_STD) + rgb.new_tensor(CHANNEL_MEAN)).clamp(0, 1)).reshape(b, -1, 3)',mode='eval').body
                edits+=1
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='color' for t in node.targets) and isinstance(node.value,ast.Call):
                assert '0.1 ** 2' in ast.unparse(node.value)
                node.value=ast.parse('torch.exp(-torch.cdist(pixels, pixels).square() / (2 * COLOR_SIGMA ** 2))',mode='eval').body
                edits+=1
        assert edits==2
        ns=dict(original.__dict__,CHANNEL_MEAN=cfg['preprocessing']['mean'],CHANNEL_STD=cfg['preprocessing']['std'],COLOR_SIGMA=calibration['calibrated_color_sigma'])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),__file__,'exec'),ns)
        original.eigen_cues=ns['eigen_cues']
    objective=original.EagleObjective(cfg)
    if arm in ('negative','combined'):
        tree=ast.parse((Path(original.__file__).parent/'vendor/modules.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CorrespondenceLoss')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='helper')
        edits=0
        for node in ast.walk(fn):
            if isinstance(node,ast.If) and isinstance(node.test,ast.Name) and node.test.id=='POS':
                assert len(node.orelse)==1 and isinstance(node.orelse[0],ast.Assign)
                node.orelse[0].value=ast.Name(id='NEGATIVE_SHIFT',ctx=ast.Load());edits+=1
        assert edits==1
        ns=dict(_ns,NEGATIVE_SHIFT=calibration['negative_fixed_q90'])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),__file__,'exec'),ns)
        objective.corr.helper=ns['helper'].__get__(objective.corr,CorrespondenceLoss)
    return objective


BASE_EIGEN=original.eigen_cues
