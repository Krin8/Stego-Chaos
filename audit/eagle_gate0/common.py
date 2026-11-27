"""Relocate the existing protected audit environment without editing it."""
from pathlib import Path
_source = Path(__file__).resolve().parents[1]/'eagle_fix/common.py'
exec(compile(_source.read_text().replace("OUT = Path(__file__).resolve().parent", "OUT = Path(__file__).resolve().parent"), str(_source), 'exec'), globals())
torch.set_num_threads(4)
os.environ.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
sys.path.append(str(ROOT/'audit/eagle_fix'))
