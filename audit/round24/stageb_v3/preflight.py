"""Repeat the historical access audit and time gate after verifying the rerun seal."""
import datetime
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
out = Path(__file__).resolve().parent
audit = out.parent
root = audit.parents[1]
stage = audit/'stagea_rerun_v3'
scratch = Path.home()/'stego_scratch/round24'

def sha(p):
    if p.stat().st_flags & 0x40000000:
        raise RuntimeError('Online-only metadata: '+str(p))
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(p): return json.loads(p.read_text())

def write(name,obj):
    p=out/name
    p.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
    p.with_suffix('.json.sha256').write_text(sha(p)+'  '+p.name+'\n')

def main():
    seal = stage/'STAGEA_V3_SEAL.json'
    if sha(seal) != seal.with_suffix('.json.sha256').read_text().split()[0]:raise RuntimeError('seal mismatch')
    for p,h in read(seal)['sha256'].items():
        if sha(Path(p))!=h:raise RuntimeError('Stage A seal member mismatch '+p)
    test=set((root/'audit/round15/TEST.txt').read_text().split())
    dev=set((root/'audit/round15/DEVELOPMENT.txt').read_text().split())
    assert len(test)==80 and len(dev)==128 and not dev & test
    prior = audit/'stageb_preflight/HISTORICAL_AMOS_LABEL_AUDIT.json'
    assert sha(prior)==prior.with_suffix('.json.sha256').read_text().split()[0]
    assert read(prior)['result'].startswith('PASS')
    previous_time=datetime.datetime.fromisoformat(read(prior)["utc"]).timestamp()
    files=[];hits=[]
    for directory in sorted((root/'audit').iterdir()):
        if not directory.is_dir(): continue
        round_number=re.match(r"round(\d+)",directory.name)
        # AMOS patient labels first entered this project in Round 13. The earlier
        # numbered rounds and EAGLE/EiCue gates operated on CHAOS.
        if round_number and int(round_number.group(1))<13:continue
        if directory.name.startswith(("eagle_","eicue_")):continue
        for p in directory.rglob('*'):
            name=p.name.lower()
            if out in p.parents or p.suffix.lower() not in {'.json','.jsonl','.txt','.csv','.log'}:continue
            access_record=('label' in name and any(t in name for t in ['access','open','ledger','read']) or name=='labels.log' or 'member_open' in name)
            later_scoring_log=(directory.name.startswith(('round','p1')) and p.suffix=='.log' and any(w in name for w in ('score','decode','label','member')) and p.stat().st_mtime>previous_time)
            if not (access_record or later_scoring_log):continue
            # Round 15's complete roster explicitly includes never-opened TEST cases.
            if p==root/'audit/round15/OPENED_LABEL_LEDGER.json':
                roster=read(p)['cases']
                if read(prior)['round15_opened_ledger_test_rows_with_nonempty_tasks'] or any(r['case_id'] in test and r['label_open_tasks'] for r in roster):raise RuntimeError('TEST history in roster')
                files.append({'file':str(p),'sha256':sha(p),'classification':'split roster, checked separately against original inventory'})
                continue
            hash_value=sha(p)
            text=p.read_text()
            ids=set(re.findall(r'amos_\d{4}',text))
            files.append({'file':str(p),'sha256':hash_value,'distinct_case_ids':len(ids)})
            if ids & test:hits.append({'path':str(p),'ids':sorted(ids & test)})
    result={'pass':not hits,'files':files,'flagged_test_id_references_requiring_review':hits,'stage_a_seal':sha(seal),'prior_audit_sha256':sha(prior),'label_opens':0}
    write('TEST_LEDGER_AUDIT.json',result)
    if hits:raise RuntimeError('TEST case references found. Stop and inspect the ledger before any label access.')
    authorization=read(stage/'RESTART_BUDGET.json')
    elapsed=(time.time()-authorization['start_epoch'])/3600
    # The incident declaration projects the remaining selection, trajectories and report together.
    hours=60.62
    max_hours=72 if hours>48-elapsed else 48
    projected={'restart_elapsed_hours':elapsed,'remaining_stage_b_hours':hours,'basis':'DECLARED_BUGFIX_RERUN.md remaining Stage B projection; conservative until premise of old count-cache reuse is verified','needs_extension':max_hours==72,'hours_available':max_hours-elapsed,'fits_budget':hours<=max_hours-elapsed,'initial_approval':sha(stage/'RESTART_BUDGET.json'),'conditional_approval':sha(stage/'CONDITIONAL_EXTENSION_72H.json'),'scratch_free_GiB':shutil.disk_usage(scratch).free/2**30,'training_and_heldout_labels_opened':0}
    write('STAGEB_PROJECTION.json',projected)
    print(json.dumps(projected),flush=True)
    if not projected['fits_budget'] or projected['scratch_free_GiB']<15:raise RuntimeError('Budget or storage stop')
if __name__=='__main__': main()
