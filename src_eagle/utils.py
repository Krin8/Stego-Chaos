"""Isolated configuration and immutable output contracts."""
import argparse
import datetime
import json
from pathlib import Path
from src2.utils import ROOT, sha256, write_json, new_output, labels_closed, resolve_path, setup


def load_config(path=None):
    path = Path(path or Path(__file__).parent/'configs/ct_seed0.json').resolve()
    c = json.loads(path.read_text())
    c.update(_root=str(ROOT), _config=str(path))
    if c['preprocessing']['resolution'] != 448 or c['clustering']['k'] != 8:
        raise ValueError('This trial declares 448 input and K=8')
    return c


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--config', type=Path)
    return p


def source_hashes():
    paths = list((ROOT/'src2').glob('*.py')) + list((ROOT/'src2/configs').glob('*'))
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths if p.is_file()}


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
