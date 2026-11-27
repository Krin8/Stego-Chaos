"""Apply the opt-in, paired-RNG teacher correction once training inputs are sealed."""
from pathlib import Path
d=Path(__file__).resolve().parent
root=d.parents[1]
assert all((d/a/'complete.json').is_file() for a in ('control','aligned'))
def change(name,edits):
 p=root/name;s=p.read_text()
 for old,new in edits:
  assert s.count(old)==1,(p,old);s=s.replace(old,new)
 p.write_text(s)
change('src2/modules.py',[
('def __init__(self):\n        super().__init__()', 'def __init__(self, *, clean_teacher=False):\n        super().__init__()\n        self.clean_teacher = clean_teacher'),
('return self.dropout(features), code', '# Draw the legacy teacher mask in both modes to preserve the sampling RNG.\n        dropped_teacher = self.dropout(features)\n        return (features if self.clean_teacher else dropped_teacher), code')])
change('src2/train_segmentation.py',[
('model=StegoHead()', "model=StegoHead(clean_teacher=getattr(c, 'clean_teacher', False))"),
("a=p.parse_args();cfg=load_config(a.config)",'''p.add_argument('--clean-teacher', action='store_true',
                   help='Compute correspondence targets from the clean frozen features used for shift calibration.')
    a=p.parse_args();cfg=load_config(a.config)
    if a.clean_teacher:
        if not a.output:
            p.error('--clean-teacher requires a separate --output directory')
        cfg['training']['clean_teacher']=True''')])
