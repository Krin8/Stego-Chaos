"""One sequential run: train, fit, seal/evaluate, visualize; stop on error."""
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from .utils import ROOT,new_output,write_json,sha256,stamp,source_hashes


def main():
    out=new_output(ROOT/'src_eagle/runs/ct_seed0_workflow')
    cfg=ROOT/'src_eagle/configs/ct_seed0_full.json'
    before=source_hashes();write_json(out/'stego_source_before.json',before)
    sources={str(p.relative_to(ROOT/'src_eagle')):sha256(p) for p in (ROOT/'src_eagle').rglob('*.py') if 'runs' not in p.parts}
    write_json(out/'eagle_source_before.json',sources)
    write_json(out/'provenance.json',dict(started_at_utc=stamp(),config_sha256=sha256(cfg),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        command=[sys.executable,'-m','src_eagle.workflow'],runtime_amendment_sha256=sha256(ROOT/'src_eagle/RUNTIME_AMENDMENT.json')))
    prefix=[sys.executable,'-m']
    commands=[
        ('training',prefix+['src_eagle.train_segmentation','--config',str(cfg)]),
        ('fit',prefix+['src_eagle.fit_clusters','--config',str(cfg),'--checkpoint','src_eagle/runs/ct_seed0_training/final.pt','--output','src_eagle/runs/ct_seed0_fit']),
        ('evaluation',prefix+['src_eagle.eval_segmentation','--config',str(cfg),'--checkpoint','src_eagle/runs/ct_seed0_training/final.pt','--fit-dir','src_eagle/runs/ct_seed0_fit','--output','src_eagle/runs/ct_seed0_evaluation']),
        ('visualization',prefix+['src_eagle.visualize_segmentation','--config',str(cfg),'--evaluation-dir','src_eagle/runs/ct_seed0_evaluation','--output','src_eagle/runs/ct_seed0_visualizations'])]
    write_json(out/'commands.json',commands)
    def status(**values):
        p=out/'status.json';tmp=out/'status.tmp'
        tmp.write_text(json.dumps(dict(updated_at_utc=stamp(),**values),indent=2)+'\n');tmp.replace(p)
    try:
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
        with (out/'workflow.log').open('x') as log:
            for phase,cmd in commands:
                # Reject code changes between phases. Never silently continue
                # with a different source version after a long training run.
                current={str(p.relative_to(ROOT/'src_eagle')):sha256(p) for p in (ROOT/'src_eagle').rglob('*.py') if 'runs' not in p.parts}
                if current!=sources or source_hashes()!=before:raise RuntimeError('Source changed during workflow')
                status(state='running',phase=phase)
                log.write(stamp()+' '+json.dumps(cmd)+'\n');log.flush()
                subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        metrics=ROOT/'src_eagle/runs/ct_seed0_evaluation/metrics.json'
        data=json.loads(metrics.read_text())
        write_json(out/'RESULTS.json',dict(completed_at_utc=stamp(),metrics_sha256=sha256(metrics),
            units='fractions',selected_cluster=data['selected_cluster'],
            patient_summaries={name:{scale:result['patient_summary'] for scale,result in scales.items()} for name,scales in data['results'].items()},
            caveat='Exploratory development data; inherited choices used labels historically; N2 naming reads no labels.'))
        status(state='complete',metrics=str(metrics),checkpoint=str(ROOT/'src_eagle/runs/ct_seed0_training/final.pt'),
               figures=str(ROOT/'src_eagle/runs/ct_seed0_visualizations'),stego_sources_unchanged=source_hashes()==before)
    except BaseException as error:
        (out/'failure.txt').write_text(traceback.format_exc())
        status(state='failed',error=str(error));raise


if __name__=='__main__':main()
