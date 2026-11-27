"""Finish only after the sealed sequential suite ends; never start more training."""
from common import *
import subprocess,time

def main():
    (OUT/'completion_watcher_started.json').write_text(json.dumps(dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=sha(Path(__file__))),indent=2))
    while True:
        p=OUT/'suite_status.json'
        try:status=json.loads(p.read_text())
        except (FileNotFoundError,json.JSONDecodeError):time.sleep(20);continue
        if status['state']=='stopped_on_error':
            dump('completion_status.json',dict(state='blocked',error=status.get('error'),restarted=False));return
        if status['state']=='training_complete':break
        time.sleep(20)
    decision=read(OUT/'decision.json')
    if decision['selected']:
        command='python3 audit/eagle_fix/final_validation.py'
        subprocess.run([sys.executable,str(OUT/'run_logged.py'),command],cwd=ROOT,check=True)
    subprocess.run([sys.executable,str(OUT/'run_logged.py'),'python3 audit/eagle_fix/report.py'],cwd=ROOT,check=True)
    report=OUT/'REPORT.md'
    # Append final result without editing any sealed executable or rule.
    if decision['selected']:
        r=read(OUT/'final_validation/metrics.json')
        lines=['','## Final single validation experiment','',
               'Development result, not an untouched test. Selection was frozen on train16; N2 naming used no labels.',
               '', '|Prediction|Native patient-mean IoU % ± sample SD|Native Dice % ± sample SD|',
               '|---|---:|---:|']
        for name in ['hard','refined']:
            s=r['results'][name]['512']['patient_summary']['pooled'];i=s['liver_iou'];d=s['liver_dice']
            lines.append(f'|{name}|{100*i["mean"]:.4f} ± {100*i["std"]:.4f}|{100*d["mean"]:.4f} ± {100*d["std"]:.4f}|')
        hard=100*r['results']['hard']['512']['patient_summary']['pooled']['liver_iou']['mean']
        refined=100*r['results']['refined']['512']['patient_summary']['pooled']['liver_iou']['mean']
        lines+=['',f'Hard difference versus70.90 native baseline: {hard-70.90:+.4f} points. Refined difference versus historical77.96: {refined-77.96:+.4f} points; native baseline77.943 gives{refined-77.943:+.4f}. Refinement settings differ as declared; no superiority claim follows from a mismatched refined comparison.',
                '',f'N2 selected cluster: {r["selected_cluster"]}. Complete per-patient/mean-slice/scales: final_validation/metrics.json. Label reads: exactly472 validation rows after final_validation/prediction_manifest.json; row hashes in final_validation/label_use_ledger.json. No follow-up selection permitted.']
        text=report.read_text().replace('No validation scoring has been performed in this round.','One final frozen validation experiment has now been scored; see the final section.')
        text=text.replace('- Validation: zero new validation-label reads. It remains closed unless the protocol passes and one frozen prediction set is ready for final scoring.',
            '- Validation: exactly472 validation rows were read for the one frozen experiment, after the full prediction seal. See final_validation/label_use_ledger.json.')
        report.write_text(text)
    else:
        lines=['','## Final bounded-round decision','',
               'FAILURE: no configuration passed the fixed1000-batch criterion on both seeds. No final validation experiment was run; validation labels remained closed. This round does not establish that a corrected EAGLE beats the frozen baseline.']
    with report.open('a') as f:f.write('\n'.join(lines)+'\n')
    seal=read(OUT/'protocol_seal.json');changed=[p for p,h in seal['files'].items() if sha(ROOT/p)!=h]
    assert not changed,changed
    dump('completion_status.json',dict(state='complete',decision=decision['outcome'],validation_scored=bool(decision['selected']),sealed_inputs_unchanged=True))
    outputs={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.rglob('*') if p.is_file() and p.name not in ['output_manifest.json','commands.txt','command_outputs.txt'] and not p.name.endswith('_provenance.json')}
    dump('output_manifest.json',dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=outputs,
        excluded_mutable_logs=['commands.txt','command_outputs.txt','*_provenance.json'],protocol_sha256=sha(OUT/'PROTOCOL.md')))
    print('Completed bounded EAGLE audit; see REPORT.md',flush=True)


if __name__=='__main__':
    try:main()
    except Exception as e:
        dump('completion_status.json',dict(state='blocked',error=repr(e),automatic_restart=False));raise
