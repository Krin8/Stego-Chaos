"""Wait for the already-running E0 readout; enforce six-hour gate, then launch once."""
from common import *
import traceback
log('launch_coordinator_started')
try:
 q=P/'E0_seed0/readout0000/seal.json'
 while not q.with_suffix('.sha256').exists():
  # No new computation while waiting, and no rerun of the frozen baseline.
  proc=subprocess.check_output(['ps','-axo','pid=,args='],text=True)
  running=any(len(v)==2 and Path(v[1].split(None,1)[0]).name.lower().startswith('python') and 'eagle_e2/readout.py E0 0 0' in v[1] for v in (l.strip().split(None,1) for l in proc.splitlines()))
  if not running:raise RuntimeError('E0 readout stopped before sealing; inspect preflight/e0_readout_timing.log')
  time.sleep(15)
 verify(q,q.with_suffix('.sha256').read_text().split()[0]);base=read(q)
 for f,h in base['files'].items():verify(q.parent/f,h)
 prep=read(PF/'prepare_seal.json');assert prep['passed']
 for f,h in prep['files'].items():
  if f!='prepare.log':verify(PF/f,h)
 assert np.array_equal(np.load(q.parent/'prototypes.npy'),np.load(PF/'prototypes.npy')[0]),'E0 prototype reproducibility'
 assert read(PF/'static_checks.json')['init_all_pass']
 timing=read(P/'timing/complete.json');assert timing['batches']==20 and timing['optimizer_steps']==0
 per=timing['seconds']/20
 # 8 full readouts: E0 both seeds and E1b 0/300/500 both seeds.
 # Add 50% margin to measured training, 25% to measured complete readout,
 # and a conservative full extraction estimate plus 15min for scores/seals.
 components=dict(training_1000=per*1000*1.5,readouts8=base['seconds']*8*1.25,extraction=per/48*len(ALL)*2*2,scoring_hashing=900,preflight=prep['seconds']+timing['seconds'])
 total=sum(components.values())
 gate=dict(utc=stamp(),passed=total<=21600,projected_total_hours=total/3600,components_seconds=components,measured_20_batches_seconds=timing['seconds'],measured_full_E0_readout_seconds=base['seconds'],zero_optimizer_steps_so_far=True,label_reads=0,method='timing only, no efficacy scores; explicit conservative margins; no claim of guaranteed wall time')
 put(PF/'timing_gate.json',gate);seal(PF/'timing_gate.json');print('TIME_GATE',json.dumps(gate),flush=True)
 if not gate['passed']:
  put(P/'status.json',dict(stage='awaiting_runtime_approval',**gate));(P/'REPORT.md').write_text('# Gate E2: time gate stopped before training\n\nProjected total: '+str(total/3600)+' hours, above the six-hour cap. No optimizer steps or labels read. User approval required to proceed.\n\nSee preflight/timing_gate.json, preflight/init_checks.json and PROTOCOL.md.\n');sys.exit(0)
 launch=dict(utc=stamp(),files={str(f.relative_to(P)):sha(f) for f in list(P.glob('*.py'))+[P/'PROTOCOL.md',P/'split.json',P/'source_input_hashes.json',PF/'timing_gate.json',PF/'prepare_seal.json',PF/'static_checks.json']},label_reads=0,optimizer_steps=0)
 put(P/'launch.json',launch);seal(P/'launch.json')
 with (P/'commands.txt').open('a') as f:f.write(stamp()+' '+subprocess.list2cmdline([sys.executable,'-B',str(P/'suite.py')])+'\n')
 subprocess.run([sys.executable,'-B',str(P/'suite.py')],cwd=ROOT,check=True)
except BaseException:
 err=traceback.format_exc();put(P/'coordinator_error.json',dict(utc=stamp(),error=err));raise
