import inspect
from run import *
from run import out,main
assert not (out/'prediction_seal.json').exists()
mh=p.sha(out/'mappings.json')
assert (out/'mappings.sha256').read_text().strip()==mh
preds={}
for c in cases:
    nums=p.read(n.OUT/'naming.json')[f'f{p.cases[c]}_K32']
    assert nums==p.read(out/'mappings.json')[str(p.cases[c])]['ids'][1:]
    ref=n.OUT/'predictions'/f'{c}.npz';p.check(ref,old['cases'][c]['sha256'])
    q=out/'predictions'/f'{c}.npz'
    with np.load(q) as ar,np.load(ref) as original:
        a=original['masks'][1];a[:,1]&=~a[:,0]
        assert np.array_equal(a,ar['masks']),c
    preds[c]=p.sha(q)
dump('prediction_seal.json',dict(cases=preds,mapping=mh,code=p.sha(out/'run.py'),resume=p.sha(out/'resume.py'),decl=p.sha(out/'DECLARED.md'),recovery='After final hash function received a string instead of a Path, verified all 128 outputs bitwise against independently sealed N1 same-ID outputs with declared overlap priority. No prediction regenerated.'))
import textwrap
exec(textwrap.dedent(inspect.getsource(main).split('    rows=[]')[1]).replace('\n','\n') if False else 'rows=[]\n'+textwrap.dedent(inspect.getsource(main).split('    rows=[]\n')[1]))
