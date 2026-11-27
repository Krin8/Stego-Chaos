"""Counts only: DICOM header tags or a cohort-documentation CSV; never pixels/labels."""
import argparse,csv,json
from pathlib import Path
from collections import Counter
from runtime import OUT,ROOT,install
p=argparse.ArgumentParser(__doc__);p.add_argument('directory',type=Path);p.add_argument('--rules',type=Path,required=True);p.add_argument('--documentation-table',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--audit-name',required=True);a=p.parse_args()
if not a.output.resolve().is_relative_to(OUT):raise ValueError('Round11 output only')
if a.output.exists():raise FileExistsError(a.output)
paths=[] if a.documentation_table else sorted(x for x in a.directory.rglob('*.dcm') if not any(k.lower() in ('ground','labels','masks','outphase') for k in x.parts))
install(a.audit_name,paths)
from metadata import header,sequence_from_metadata
from geometry import orientation
from types import SimpleNamespace
rules=json.loads(a.rules.read_text())['sequence_rules'];groups={}
if a.documentation_table:
 if not a.documentation_table.resolve().is_relative_to(a.directory.resolve()):raise ValueError('Documentation table must reside in requested directory')
 rows=list(csv.DictReader(a.documentation_table.open()))
 for row in rows:
  if not row.get('documentation_source'):raise ValueError('Documentation provenance required')
  key=(row['Modality'],row['patient'],row['series_uid']);groups.setdefault(key,[]).append(row)
else:
 for path in paths:
  ds=header(path);key=(str(getattr(ds,'Modality','')),str(getattr(ds,'PatientID','')),str(getattr(ds,'SeriesInstanceUID','')))
  row={k:str(getattr(ds,k,'')) for k in ['Modality','SeriesDescription','ProtocolName','SequenceName','ImageType']}
  row['path']=str(path);row['iop']=list(map(float,getattr(ds,'ImageOrientationPatient',[])))
  row['multiframe']=int(getattr(ds,'NumberOfFrames',1))!=1
  groups.setdefault(key,[]).append(row)
records=[]
for (mod,pid,uid),rows in groups.items():
 try:
  if not uid:raise ValueError('Missing series UID')
  seqs={sequence_from_metadata(SimpleNamespace(**r),rules) for r in rows}
  if len(seqs)!=1:raise ValueError('Inconsistent sequence signatures within series')
  if not a.documentation_table:
   for r in rows:
    if r['multiframe']:raise ValueError('Enhanced/multiframe unsupported')
    orientation(r['iop'])
  seq=next(iter(seqs));reason=None
 except ValueError as e:seq=None;reason=str(e)
 records.append(dict(modality=mod,patient=pid,series_uid=uid,sequence=seq,eligible=reason is None,reason=reason,instances=len(rows),geometry_verified=not bool(a.documentation_table)))
out={'mode':'documentation only' if a.documentation_table else 'DICOM headers only','scope':'metadata eligibility, not licence/case/annotation completeness','pixel_arrays_opened':0,'label_files_opened':0,'counts_by_modality':dict(Counter(r['modality'] for r in records if r['eligible'])),'counts_by_sequence':dict(Counter(r['sequence'] for r in records if r['eligible'])),'excluded_series':sum(not r['eligible'] for r in records),'records':records}
a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
