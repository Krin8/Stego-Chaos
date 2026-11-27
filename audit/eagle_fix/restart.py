"""Explicitly authorized fresh retry; reuse sealed calculations and decision gates."""
from common import *
import argparse,atexit


def physical_name(arm,seed):
    name=f'{arm}_seed{seed}'
    return name+'_retry1' if name=='color_seed0' else name


def reuse_completed_control():
    complete=read(OUT/'control_seed0/complete.json')
    assert complete['batch']==2000 and complete['sources_unchanged']
    for batch in [250,500,750,1000,1500,2000]:
        prefix=OUT/f'control_seed0/batch{batch:04d}'
        meta=read(str(prefix)+'_checkpoint.json')
        assert sha(str(prefix)+'.pt')==meta['sha256']
        r=read(str(prefix)+'_readout.json')
        assert r['checkpoint_sha256']==meta['sha256']


class TransportOnly(ast.NodeTransformer):
    def visit_JoinedStr(self,node):
        text=ast.unparse(node)
        replacements={
            "f'{arm}_seed{seed}'":"physical_name(arm, seed)",
            "f'{arm}_seed{seed}/batch1000_readout.json'":"physical_name(arm, seed) + '/batch1000_readout.json'",
            "f'{arm}_seed{seed}/batch{batch:04d}_readout.json'":"physical_name(arm, seed) + f'/batch{batch:04d}_readout.json'",
            "f'{arm}_seed0/batch1000.pt'":"physical_name(arm, 0) + '/batch1000.pt'",
        }
        if text in replacements:return ast.copy_location(ast.parse(replacements[text],mode='eval').body,node)
        return self.generic_visit(node)

    def visit_Constant(self,node):
        if isinstance(node.value,str):
            value=node.value
            value=value.replace('python3 audit/eagle_fix/train_bounded.py --arm ','python3 audit/eagle_fix/restart.py --mode train --arm ')
            value=value.replace('python3 audit/eagle_fix/report.py','python3 audit/eagle_fix/restart.py --mode report')
            value=value.replace('python3 audit/eagle_fix/final_validation.py','python3 audit/eagle_fix/restart.py --mode final')
            if value=='completion_watcher_started.json':value='restart_completion_started.json'
            return ast.copy_location(ast.Constant(value=value),node)
        return node


def load(filename):
    path=track(OUT/filename);tree=ast.parse(path.read_text())
    # Execute imports/functions only, never an old command-line entry point.
    tree.body=[n for n in tree.body if not (isinstance(n,ast.If) and '__name__' in ast.unparse(n.test))]
    tree=TransportOnly().visit(tree)
    if filename=='bounded_suite.py':
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        run=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        assert isinstance(run.body[0],ast.Assign) and ast.unparse(run.body[0].targets[0])=='name'
        run.body[1:1]=ast.parse("if arm == 'control' and seed == 0:\n    reuse_completed_control()\n    runs.append(name)\n    return").body
    ast.fix_missing_locations(tree)
    ns=dict(__name__='fresh_retry_adapter',__file__=str(Path(__file__).resolve()),physical_name=physical_name,reuse_completed_control=reuse_completed_control)
    exec(compile(tree,str(path),'exec'),ns)
    if filename=='bounded_suite.py':ns['write_report']=write_report
    return ns


def write_report():
    load('report.py')['write_report']()
    with (OUT/'REPORT.md').open('a') as f:
        f.write('\n## Authorized interruption recovery\n\nColor seed0 was interrupted after507 batches. Its original directory and checkpoints are preserved; retry1 starts from batch0 with the same sealed configuration. Control2000 is reused after checkpoint/readout hash verification. Decision gates exclude the interrupted partial run and use color_seed0_retry1. See RESTART_20261101.md and restart_seal.json. No automatic second retry.\n')


def verify():
    seal=read(OUT/'protocol_seal.json')
    for path,h in seal['files'].items():assert sha(ROOT/path)==h,path
    finish=read(OUT/'FINISH_TOOLING.json')
    for path,h in finish['files'].items():assert sha(OUT/path)==h,path
    for filename in ['train_bounded.py','bounded_suite.py','report.py','final_validation.py','finish_when_ready.py']:load(filename)
    assert physical_name('color',0)=='color_seed0_retry1'
    assert physical_name('color',1)=='color_seed1'
    reuse_completed_control()
    process_snapshot=load('train_bounded.py')['overlap']()
    (OUT/'restart_process_check.txt').write_text(process_snapshot)
    print('Original seals and completed control verified; transport-only retry adapter compiled; no overlapping training.',flush=True)


def finish_provenance():
    mode=ARGS.mode
    name=f'restart_{mode}'
    if mode=='train':name=physical_name(ARGS.arm,ARGS.seed)+'/restart_trainer'
    if not (OUT/name).parent.exists():name=name.replace('/','_')
    dump(name+'_provenance.json',dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),inputs=INPUTS,project_files_opened=sorted(READS)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['verify','suite','train','report','final'],required=True)
    p.add_argument('--arm',choices=['control','color','negative','combined']);p.add_argument('--seed',type=int,choices=[0,1]);ARGS=p.parse_args()
    atexit.unregister(finish);atexit.register(finish_provenance)
    if ARGS.mode=='verify':verify()
    else:
        seal=read(OUT/'restart_seal.json')
        for path,h in seal['files'].items():assert sha(OUT/path)==h,path
        if ARGS.mode=='train':load('train_bounded.py')['run'](ARGS.arm,ARGS.seed)
        elif ARGS.mode=='report':write_report()
        elif ARGS.mode=='final':load('final_validation.py')['main']()
        else:
            try:
                verify()
                load('bounded_suite.py')['main']()
                load('finish_when_ready.py')['main']()
            except Exception as e:
                dump('suite_status.json',dict(state='stopped_on_error',error=repr(e),automatic_restart=False,retry='explicit user-authorized retry1'))
                write_report();raise
