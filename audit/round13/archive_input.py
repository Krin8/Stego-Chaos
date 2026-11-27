"""Read an eligible, publicly labelled image member from verified local AMOS archive."""
from pathlib import Path
import gzip,hashlib,json,zipfile
import numpy as np
import nibabel as nib
from geometry import affine_rule,to_canonical
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]

def load_public_image(case_id):
    census=json.loads((OUT/'HEADER_CENSUS.json').read_text())
    matches=[r for r in census['records'] if r['case_id']==case_id]
    if len(matches)!=1 or not matches[0]['eligible_header']:
        raise ValueError('Case is absent or failed the declared public-label/header gate')
    record=matches[0]
    if record['split'] not in ('training','validation'):
        raise ValueError('Unlabelled/test cases are prohibited')
    checks=json.loads((OUT/'AMOS_CHECKSUMS.json').read_text())
    if not all(r['matches'] for r in checks['files']):raise ValueError('Archive provenance gate failed')
    archive=ROOT/'external_data/amos22/amos22.zip'
    if archive.stat().st_flags&0x40000000:raise ValueError('Archive online-only')
    with zipfile.ZipFile(archive) as handle:
        info=handle.getinfo(record['source_zip_member'])
        if f'{info.CRC:08x}'!=record['zip_crc32']:raise ValueError('ZIP member identity changed')
        compressed=handle.read(info) # ZIP CRC is checked by zipfile on complete read.
    raw=gzip.decompress(compressed)
    if hashlib.sha256(raw[:348]).hexdigest()!=record['header_sha256']:
        raise ValueError('NIfTI header changed since census')
    image=nib.Nifti1Image.from_bytes(raw)
    if image.header.get_xyzt_units()[0]!='mm':raise ValueError('Unknown physical units')
    sform,scode=image.get_sform(coded=True);qform,qcode=image.get_qform(coded=True)
    if not(scode or qcode):raise ValueError('Coded affine required')
    if scode and qcode and not np.allclose(sform,qform,rtol=0,atol=1e-4):raise ValueError('Conflicting affines')
    rule=affine_rule(sform if scode else qform,image.shape)
    # NIfTI storage scaling is applied once by ArrayProxy/get_fdata.
    values=image.get_fdata(dtype=np.float64)
    if not np.isfinite(values).all():raise ValueError('Nonfinite image values')
    receipt=dict(case_id=case_id,member=record['source_zip_member'],member_sha256=hashlib.sha256(compressed).hexdigest(),member_crc32=record['zip_crc32'],header_sha256=record['header_sha256'],native_shape=list(image.shape),slope=float(getattr(image.dataobj,'slope',1)),intercept=float(getattr(image.dataobj,'inter',0)),label_file_opened=False,zip_crc_checked=True)
    return to_canonical(values,rule),rule,receipt
