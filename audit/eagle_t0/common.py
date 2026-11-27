"""Read-only reusable diagnostic environment and provenance helpers."""
import ast
import atexit
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
os.environ.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  MPLBACKEND='Agg', MPLCONFIGDIR=str(OUT/'mpl'), TORCHINDUCTOR_CACHE_DIR=str(OUT/'torchinductor'))
tempfile.tempdir = str(OUT)
INPUTS = {}
READS = set()
ALLOW_TRAIN_CONTAINER = False

def guard(event, args):
    if event == 'open' and not isinstance(args[0], int):
        path, mode, flags = args
        p = Path(os.fsdecode(path)).resolve()
        if '/val/labels/' in str(p) or p.name=='val_labels.npy' or ('scoring_masks' in p.name and not ALLOW_TRAIN_CONTAINER):
            raise PermissionError('Validation/mixed label arrays are closed in this training round: '+str(p))
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (isinstance(flags, int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing and not p.is_relative_to(OUT) and str(p) != '/dev/null':
            raise PermissionError('Diagnostic writes must stay under audit/eagle_fix: '+str(p))
        if not writing and p.is_relative_to(ROOT):
            READS.add(str(p.relative_to(ROOT)))
    elif event == 'os.mkdir':
        p = Path(os.fsdecode(args[0])).resolve()
        if not p.exists() and not p.is_relative_to(OUT):
            raise PermissionError(str(p))
    elif event in ('os.rename', 'os.remove', 'os.rmdir'):
        for p in args[:2] if event == 'os.rename' else args[:1]:
            if not Path(os.fsdecode(p)).resolve().is_relative_to(OUT):
                raise PermissionError(str(p))
    elif event == 'socket.connect':
        raise PermissionError('No diagnostic network access')

sys.addaudithook(guard)
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

torch.set_num_threads(2)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20), b''):
            h.update(block)
    return h.hexdigest()

def track(path):
    p = Path(path)
    if not p.is_absolute():p = ROOT/p
    p = p.resolve()
    key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    if key not in INPUTS:
        INPUTS[key] = dict(bytes=p.stat().st_size, sha256=sha(p))
    return p

def read(path):return json.loads(track(path).read_text())
def array(path):return np.load(track(path), mmap_mode='r', allow_pickle=False)
def dump(name, value):
    def convert(x):
        if isinstance(x, np.generic):return x.item()
        if isinstance(x, np.ndarray):return x.tolist()
        raise TypeError(type(x).__name__)
    text=json.dumps(value, indent=2, allow_nan=False, default=convert)
    (OUT/name).write_text(text+'\n')

def reuse(path, names):
    path = track(path)
    tree = ast.parse(path.read_text())
    ns = dict(np=np, torch=torch, F=F, ndi=ndi)
    for name in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name==name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
    return ns

def finish():
    name=Path(sys.argv[0]).stem
    if name=='snapshot_readout' and '--run' in sys.argv and '--batch' in sys.argv:
        name=sys.argv[sys.argv.index('--run')+1]+'/batch'+format(int(sys.argv[sys.argv.index('--batch')+1]),'04d')+'_readout'
    elif name in ('train_bounded','trainer') and '--arm' in sys.argv and '--seed' in sys.argv:
        name=sys.argv[sys.argv.index('--arm')+1]+'_seed'+sys.argv[sys.argv.index('--seed')+1]+'/trainer'
        if '--benchmark' in sys.argv:name=name.replace('/trainer','_timing/trainer')
        if not (OUT/name).parent.exists():name='failed_'+name.replace('/','_')
    dump(name+'_provenance.json', dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        script=str(Path(sys.argv[0]).resolve()), inputs=INPUTS, project_files_opened=sorted(READS),
        label_arrays_opened=sorted(p for p in READS if 'scoring_masks' in p or '/Ground/' in p or '/labels/' in p)))
atexit.register(finish)
