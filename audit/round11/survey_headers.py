from runtime import *
base=ROOT/'src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets'
paths=[]
for patient in sorted((base/'CT').iterdir()):
 if patient.is_dir():paths.extend(sorted((patient/'DICOM_anon').glob('*.dcm')))
for patient in sorted((base/'MR').iterdir()):
 if patient.is_dir():
  paths.extend(sorted((patient/'T1DUAL/DICOM_anon/InPhase').glob('*.dcm')))
  paths.extend(sorted((patient/'T2SPIR/DICOM_anon').glob('*.dcm')))
install('header_survey_v2',paths)
from metadata import record,sequence_from_metadata
import math,csv
rules=json.loads((OUT/'CHAOS_DRY_RUN_IMAGES.json').read_text())['sequence_rules']
groups={};records=[];errors=[]
for path in paths:
 try:
  r,ds=record(path);r['header_patient_id']=r['patient'];r['patient']=path.relative_to(base).parts[1];r['sequence']=sequence_from_metadata(ds,rules)
  key=(r['sequence'],r['patient'],r['series_uid']);groups.setdefault(key,[]).append(r);records.append(r)
 except Exception as e:errors.append({'path':str(path),'error':str(e)})
rows=[]
for (seq,pid,uid),rr in sorted(groups.items(),key=lambda x:(x[0][0],int(x[0][1]),x[0][2])):
 row=dict(sequence=seq,patient=pid,series_uid=uid,slices=len(rr))
 for axis in ['column','row','normal']:
  row[axis+'_min_deg']=min(r['angles_deg'][axis] for r in rr);row[axis+'_max_deg']=max(r['angles_deg'][axis] for r in rr)
 rows.append(row)
maximum=max(r[k] for r in rows for k in ('column_max_deg','row_max_deg','normal_max_deg'))
tol=max(.1,math.ceil(maximum*10)/10)
result=dict(timestamp_utc=stamp(),files=len(paths),series=len(rows),max_angle_deg=maximum,tolerance_deg=tol,errors=errors,series_table=rows,header_records=records)
(OUT/'HEADER_SURVEY.json').write_text(json.dumps(result,indent=2)+'\n')
with (OUT/'ANGLE_TABLE.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'orientation_contract.json').write_text(json.dumps({'max_angle_deg':tol,'header_max_deg':maximum,'orthogonality_tolerance':.001,'rule':'nearest signed permutation, no resampling','source':'HEADER_SURVEY.json'},indent=2)+'\n')
assert not errors,errors
assert all(sum(r['sequence']==s for r in rows)==20 for s in ['CT','T1DUAL','T2SPIR'])
print(json.dumps({k:result[k] for k in ['files','series','max_angle_deg','tolerance_deg','errors']},indent=2))
print({s:sum(r['slices'] for r in rows if r['sequence']==s) for s in ['CT','T1DUAL','T2SPIR']})
