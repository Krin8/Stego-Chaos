"""Remove only this E2 seed's reproducible code materializations after sealing readouts."""
from common import *
seed=int(sys.argv[1]);assert seed in [0,1];folder=P/f'E1b_seed{seed}'
for b in [0,300,500]:
 q=folder/f'readout{b:04}/seal.json';verify(q,q.with_suffix('.sha256').read_text().split()[0])
 for name,h in read(q)['files'].items():verify(q.parent/name,h)
receipts=[]
for b in [300,500]:
 q=folder/f'codes{b:04}.npy';meta=read(q.with_suffix('.json'));verify(q,meta['sha256']);ck=folder/f'batch{b:04}.pt';verify(ck,read(ck.with_suffix('.json'))['sha256'])
 receipts.append(dict(path=str(q),sha256=meta['sha256'],bytes=q.stat().st_size,checkpoint=str(ck),checkpoint_sha256=sha(ck),reason='new E2 temporary code materialization; all outputs sealed; reproducible using extract.py'))
 q.unlink()
put(folder/'temporary_removal_receipt.json',dict(utc=stamp(),files=receipts))
