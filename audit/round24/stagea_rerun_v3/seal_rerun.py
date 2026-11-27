"""Verify all regenerated outputs against the approved Stage A and bind the rerun."""
import hashlib
import json
import shutil
from pathlib import Path

out = Path(__file__).resolve().parent
audit = out.parent
scratch = Path.home() / 'stego_scratch/round24/stagea_rerun_v3'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise RuntimeError(str(message))


def checked(path, expected):
    require(digest(path) == expected, path)
    return load(path)


def main():
    old_seal = audit / 'ROUND24_AMENDMENT_4_STAGEA_SEAL.json'
    checked(old_seal, 'c858a453ba0b80b7edfad0c3e138468ee3d97166add1ad8b4fe1fd11f29ffeae')
    manifests = {}
    for directory in (audit, out):
        for typ, name in [('hard', 'ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json'),
                          ('soft', 'NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.json')]:
            path = directory / name
            if directory == audit:
                artifacts = load(old_seal)['artifacts']
                require(digest(path) == artifacts[name]['sha256'], path)
            else:
                side = path.with_suffix('.json.sha256') if typ == 'hard' else path.with_suffix('.sha256')
                require(digest(path) == side.read_text().split()[0], path)
            man = load(path)
            require(man['map_count'] == 23040 and man['labels_opened'] == 0, path)
            manifests[directory, typ] = {(u['fold'], u['arm']): u for u in man['units']}
    count = 0
    for fold in range(5):
        for arm in ('W','R'):
            require(shutil.disk_usage(scratch).free >= 15 * 2**30, 'scratch floor')
            indexes = {}
            for directory in (audit, out):
                for typ in ('hard','soft'):
                    unit = manifests[directory, typ][fold, arm]
                    path = Path(unit['index_path' if typ == 'hard' else 'path'])
                    if directory == audit and typ == 'soft' and (out/'verified_prior_soft_indexes'/path.name).exists():
                        path = out/'verified_prior_soft_indexes'/path.name
                    data = checked(path, unit['index_sha256'])
                    rows = {(r['case'],r['snapshot'],r['K']):r for r in data['maps']}
                    require(len(rows) == 2304, path)
                    indexes[directory,typ] = rows
            for key, hard in indexes[out,'hard'].items():
                old = indexes[audit,'hard'][key]
                for field in ('map_sha256','normalized_code_tensor_sha256','center_sha256','body_sha256','checkpoint_sha256'):
                    require(hard[field] == old[field], (fold,arm,key,field))
                require(digest(hard['map_path']) == hard['map_sha256'], hard['map_path'])
                new_receipt = checked(Path(hard['receipt_path']), hard['receipt_sha256'])
                old_receipt = checked(Path(old['receipt_path']), old['receipt_sha256'])
                require(new_receipt['feature_sha256'] == old_receipt['feature_sha256'], (fold,arm,key,'features'))
                soft = indexes[out,'soft'][key]
                require(soft['sha256'] == indexes[audit,'soft'][key]['sha256'], (fold,arm,key,'soft'))
                require(soft['cluster_map_sha256'] == hard['map_sha256'], (fold,arm,key,'hard-soft'))
                case, snap, k = key
                file = scratch/'candidate_ndense_soft_scores_amend4'/f'fold_{fold}'/arm/case/f'batch{snap:04d}_K{k}.npy'
                require(load(file.with_suffix('.json')) == soft and digest(file) == soft['sha256'], file)
                count += 1
    choices = 'N1_N2_N3_ND_CHOICES_AMEND4.json'
    require(load(audit/choices)['records'] == load(out/choices)['records'], 'naming records differ')
    det = load(out/'ROUND24_AMENDMENT_4_DETERMINISM_RESULT.json')
    require(det['all_bitwise_equal'] and det['code_tensor_hash_equal_count'] == 461, 'determinism')
    require(count == 23040,'incomplete map grid')
    inputs = [audit/n for n in ('DECLARED.md','DECLARED_STAGEB_ADDENDUM_1.md','DECLARED_BUGFIX_RERUN.md','DECLARED_BUGFIX_RERUN_ADDENDUM_2.md','RUN24_TRAINING_SEAL.json','cluster_map_readout.py','regenerate_cluster_maps_rerun_v3.py')]
    inputs.extend(audit.glob('DECLARED_AMENDMENT_*.md'))
    inputs.extend(audit.glob('DECLARED_ADDENDUM_*.md'))
    members = [p for p in out.iterdir() if p.is_file() and p.suffix in ('.py','.json') and p.name != 'STAGEA_V3_SEAL.json']
    seal = {'stage':'Round24 corrected Stage A v3','previous_verified_seal':digest(old_seal),'matched_hard_maps':count,'matched_soft_maps':count,'matched_fits':180,'determinism_sample':461,'DEV_label_opens':0,'TEST_label_opens':0,'MRI_label_opens':0,'sha256':{str(p):digest(p) for p in inputs+members}}
    target = out/'STAGEA_V3_SEAL.json'
    target.write_text(json.dumps(seal,sort_keys=True,indent=2)+'\n')
    h = digest(target)
    target.with_suffix('.json.sha256').write_text(h+'  '+target.name+'\n')
    for p, expected in checked(target,h)['sha256'].items():
        require(digest(p) == expected, p)
    print('VERIFIED',h,flush=True)


if __name__=='__main__':
    main()
