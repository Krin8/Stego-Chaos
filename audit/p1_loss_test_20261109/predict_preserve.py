"""Image-only K8/N2/F1 prediction generation for the feature-preservation arm."""
from pathlib import Path
import sys, json, time
import numpy as np
import torch
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'audit/p1_training_alignment'))
from run_heads import FitStore
from src2.utils import labels_closed, load_config, setup, sha256, write_json
from src2.clustering import distances, fields, embed
from src2.preprocessing import load_image, read_hu, inverse_grid
from src2.postprocessing import guided, largest
from src2.naming import accumulate, select
from src2.modules import StegoHead

TAUS = [.50, .40, .30, .25, .20, .15]

def main():
    torch.set_num_threads(2)
    cfg = load_config(ROOT / 'src2/configs/train_config.yaml')
    setup(cfg)
    store = FitStore(cfg)
    fit = store.indices('train')
    ids = [i for i, r in enumerate(store.records) if r['split'] == 'train']
    held = sorted(set(ids) - set(fit))
    assert {store.records[i]['patient'] for i in held} == {'2', '18', '23', '27'}

    model = StegoHead().eval().requires_grad_(False)
    checkpoint = HERE / 'preserve/final.pt'
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    assert state['step'] == 500
    model.load_state_dict(state['state_dict'], strict=True)

    def features(batch):
        return embed(model, store.batch(batch)).reshape(len(batch), 784, 70)

    work = np.empty((len(fit), 784, 70), np.float32)
    for j in range(0, len(fit), 16):
        batch = fit[j:j+16]
        work[j:j+len(batch)] = features(batch)
    x = work.reshape(-1, 70)
    with threadpool_limits(limits=3):
        km = KMeans(n_clusters=8, n_init=3, max_iter=100, tol=.0001,
                    algorithm='lloyd', random_state=0, copy_x=False).fit(x)
    centers = km.cluster_centers_

    # N2 uses the same sealed body-patch geometry and native CT image transform.
    geom_path = ROOT / 'audit/naming/body_patch_geometry.npy'
    geom_manifest = json.loads((ROOT / 'audit/naming/stageA_manifest.json').read_text())
    assert sha256(geom_path) == geom_manifest['output_sha256'][geom_path.name]
    geom = np.load(geom_path, mmap_mode='r', allow_pickle=False)
    sums = np.zeros((8, 4), np.float64)
    gaps = []
    for j in range(0, len(fit), 16):
        batch = fit[j:j+16]
        for i, z in zip(batch, features(batch)):
            d = distances(z, centers)
            two = np.partition(d, 1, axis=1)[:, :2]
            gaps.extend((two[:, 1] - two[:, 0]).tolist())
            raw = d.argmin(1).reshape(28, 28)
            # N2 thresholds 40..180 in raw HU; load_image is the 0..1 display window.
            hu = read_hu(store.records[i]['dicom'])
            accumulate(sums, hu, store.records[i], raw, cfg)
    naming = select(sums, cfg)
    selected = naming['selected_cluster']
    temperature = max(float(np.median(gaps)) / np.log(4), 1e-6)

    # The first seal used windowed [0,1] values for an HU-based N2 rule. Preserve
    # it unchanged and write the corrected, unscored predictions to a new folder.
    dest = HERE / 'predict_preserve_v2'
    pred_dir = dest / 'predictions'
    pred_dir.mkdir(parents=True, exist_ok=True)
    centers_path = dest / 'centers.npy'
    np.save(centers_path, centers, allow_pickle=False)
    yy, xx = np.mgrid[-3:4, -3:4]
    disk = xx*xx + yy*yy <= 9
    rows = []
    started = time.time()
    with labels_closed(), torch.inference_mode():
        for j in range(0, len(ids), 16):
            batch = ids[j:j+16]
            zs = features(batch)
            for i, z in zip(batch, zs):
                rec = store.records[i]
                assert rec['split'] == 'train'
                raw, field = fields(z, centers, temperature, selected)
                hard_grid = (raw == selected).astype(np.float32) if selected is not None else np.zeros((28, 28), np.float32)
                hard_native = inverse_grid(hard_grid, rec, mode='nearest') >= .5
                if selected is None:
                    masks = np.zeros((len(TAUS), 512, 64), np.uint8)
                else:
                    image = load_image(rec['image'], cfg)
                    soft_native = guided(inverse_grid(field, rec), image,
                                         cfg['postprocessing']['guided_size'],
                                         cfg['postprocessing']['guided_epsilon'])
                    pp = cfg['postprocessing']
                    rad = pp['closing_radius']
                    y, x = np.mgrid[-rad:rad+1, -rad:rad+1]
                    close = x*x + y*y <= rad*rad
                    values = []
                    for tau in TAUS:
                        mask = ndi.binary_fill_holes(largest(soft_native >= tau))
                        mask = ndi.binary_closing(np.pad(mask, rad), structure=close)[rad:-rad, rad:-rad]
                        values.append(np.packbits(mask, axis=-1))
                    masks = np.stack(values)
                file = pred_dir / f'{i}.npz'
                np.savez_compressed(file, clusters=raw.astype(np.uint8),
                                    hard=np.packbits(hard_native, axis=-1), f1=masks)
                rows.append(dict(index=i, sample_id=rec['sample_id'], patient=rec['patient'],
                                 fit=i in fit, file=file.name, sha256=sha256(file)))
    elapsed = time.time() - started
    write_json(dest / 'seal.json', dict(
        arm='feature_keep', checkpoint_sha256=sha256(checkpoint),
        checkpoint_step=state['step'], kmeans=dict(k=8, n_init=3, max_iter=100,
        tol=.0001, algorithm='lloyd', random_state=0), naming=naming,
        temperature=temperature, taus=TAUS, prediction_rows=len(rows),
        labels_opened=0, elapsed_seconds=elapsed,
        geometry_sha256=sha256(geom_path), rows=rows,
        protocol_sha256=sha256(HERE / 'PROTOCOL.md'),
        predictor_sha256=sha256(HERE / 'predict_preserve.py')))
    print(json.dumps({'rows': len(rows), 'fit12': len(fit), 'heldout4': len(held),
                      'n2_cluster': selected, 'temperature': temperature,
                      'elapsed_seconds': elapsed,
                      'seal_sha256': sha256(dest / 'seal.json')}, indent=2), flush=True)

if __name__ == '__main__':
    main()
