"""No updates: measure the actual training-mode dropout routing at the frozen final state."""
from common import *

p=track(OUT/'actual_correspondence.py');source=p.read_text()
changes={
    'model=EagleHead(cfg).eval().requires_grad_(False)':'model=EagleHead(cfg).train().requires_grad_(False)',
    'features=[feature_batch(aa),feature_batch(bb),fa];code=[model(f)[1] for f in features]':
        'raw_features=[feature_batch(aa),feature_batch(bb),fa];features,code=zip(*[model(f) for f in raw_features])',
    "dump('actual_correspondence_results.json'":"dump('actual_correspondence_trainmode_results.json'",
    "producer='actual_correspondence.py'":"producer='actual_correspondence_trainmode.py'",
    'dropout=False':'dropout=True',
}
for old,new in changes.items():
    assert source.count(old)==1,(old,source.count(old))
    source=source.replace(old,new)
dump('actual_correspondence_trainmode_spec.json',dict(producer='actual_correspondence_trainmode.py',
    change='Same frozen checkpoint and seed/sample. model.train() with gradients disabled. Pass both returned features and codes exactly as one_batch() does. No optimizer, no fitting.',
    source_sha256=sha(p),changes=changes,labels='train16 diagnostic only',parameter_selection=False))
exec(compile(source,str(p),'exec'),globals())
