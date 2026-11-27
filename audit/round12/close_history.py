from pathlib import Path
import json,hashlib
d=Path(__file__).resolve().parent;root=d.parents[1];rec=d/'offline_recovery'
receipt={r['path']:r for r in map(json.loads,sorted(rec.glob('20*.jsonl'))[-1].read_text().splitlines())}
counts={}
with (rec/'tree_hashes_complete.jsonl').open('w') as f:
    for r in map(json.loads,(d/'tree_hashes_offline.jsonl').read_text().splitlines()):
        if 'same_inode' not in r:continue
        p=root/'audit'/r['tree']/r['path']
        q=Path('/Users/navneetbavineni/STEGO/audit')/r['tree']/r['path']
        if not r['same_inode'] or not p.samefile(q):raise RuntimeError(str(p))
        if 'drive_sha256' not in r:
            a=receipt.get(str(p))
            if not a: # Files may already have become resident at the previous resume gate.
                assert not p.stat().st_flags&0x40000000
                with p.open('rb') as inp:h=hashlib.file_digest(inp,'sha256').hexdigest()
            else:
                assert a['ok'] and a['bytes']==r['bytes']
                h=a['sha256']
            r.update(drive_sha256=h,local_sha256=h)
            r.pop('digest_status',None)
        assert r['drive_sha256']==r['local_sha256'] and p.stat().st_size==r['bytes']
        counts[r['tree']]=counts.get(r['tree'],0)+1
        f.write(json.dumps(r)+'\n')
p=rec/'tree_hashes_complete.jsonl'
(rec/'tree_verification.json').write_text(json.dumps(dict(files=sum(counts.values()),per_tree=counts,hashes_differ=0,distinct_backup_verified=False,detail='Initial checkpoint digests retained; missing digests completed. Both path names resolve to the same files.',listing_sha256=hashlib.sha256(p.read_bytes()).hexdigest()),indent=2)+'\n')
