"""Round13 documentation/path-only census. No image/header/label/archive opens."""
from pathlib import Path
import csv,datetime,hashlib,json,sys,collections
OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]; COHORT=ROOT/'external_data/amos22'; EXTRACTED=COHORT/'extracted/amos22'
ALLOWED={COHORT/n for n in ['README.md','DOWNLOAD_REQUEST.json','DOWNLOAD_VERIFIED.json','download_status.json','RESUME_20261031.md','zenodo_record_7262581.json','labeled_data_meta_0000_0599.csv']}|{EXTRACTED/'dataset.json'}
opens=[];rejects=[]
def audit(event,args):
 if event in ('socket.connect','socket.getaddrinfo'):raise RuntimeError('No network')
 if event!='open':return
 p=args[0]
 if not isinstance(p,(str,bytes)):return
 p=Path(p).resolve()
 if COHORT in p.parents:
  if p not in ALLOWED:
   rejects.append(str(p));raise RuntimeError(f'External content not permitted: {p}')
  opens.append(str(p))
sys.addaudithook(audit)
def read(p):
 if p.stat().st_flags&0x40000000:raise RuntimeError(f'Online-only: {p}')
 return p.read_bytes()
def digest(p):return hashlib.sha256(read(p)).hexdigest()
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def status(p):
 if not p.exists():return {'path':str(p),'exists':False}
 s=p.stat();return {'path':str(p),'exists':True,'size_bytes':s.st_size,'online_only':bool(s.st_flags&0x40000000),'filesystem_flags':s.st_flags}
declaration=json.loads((OUT/'DECLARATION_MANIFEST.json').read_text())
for name,h in declaration['files'].items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==h,name
files={str(p):digest(p) for p in sorted(ALLOWED)}
z=json.loads(read(COHORT/'zenodo_record_7262581.json'));v=json.loads(read(COHORT/'DOWNLOAD_VERIFIED.json'));d=json.loads(read(EXTRACTED/'dataset.json'))
meta=read(COHORT/'labeled_data_meta_0000_0599.csv');meta_md5=hashlib.md5(meta).hexdigest();zf={x['key']:x for x in z['files']}
assert meta_md5==zf['labeled_data_meta_0000_0599.csv']['checksum'].split(':',1)[1]
assert v['md5']==zf['amos22.zip']['checksum'].split(':',1)[1]
assert (COHORT/'amos22.zip').stat().st_size==zf['amos22.zip']['size']
rows=list(csv.DictReader(meta.decode().splitlines()));fields=list(rows[0])
# Do not publish demographic contents; inspect column names for routing support only.
seq_fields=[x for x in fields if any(s in x.lower() for s in ['sequence','phase','weighting','series description','fat supp'])]
pairs=[];counts={}
for split in ['training','validation']:
 current=[]
 for r in d[split]:
  image=EXTRACTED/r['image'];label=EXTRACTED/r['label']
  case=image.name.split('.')[0]
  q={'case_id':case,'split':split,'image':status(image),'public_label_path_only':status(label)}
  pairs.append(q);current.append(q)
 counts[split]={'documented_cases':len(current),'paired_paths_present':sum(x['image']['exists'] and x['public_label_path_only']['exists'] for x in current),'image_files_online_only':sum(x['image'].get('online_only',False) for x in current),'label_files_online_only_stat_only':sum(x['public_label_path_only'].get('online_only',False) for x in current)}
provenance={'cohort_root_ct':str(EXTRACTED),'cohort_root_mri':str(EXTRACTED),'mixed_modalities':True,'public_image_directories':[str(EXTRACTED/x) for x in ['imagesTr','imagesVa']],'public_label_directories_stat_only':[str(EXTRACTED/x) for x in ['labelsTr','labelsVa']],
 'official_source_url':z['links']['self_html'],'official_download_url':zf['amos22.zip']['links']['self'],'doi':z['doi'],'download_record_version':json.loads(read(COHORT/'DOWNLOAD_REQUEST.json'))['version'],'dataset_internal_release':d['release'],'zenodo_record_modified':z['modified'],
 'archive':{'path':str(COHORT/'amos22.zip'),'current_stat':status(COHORT/'amos22.zip'),'official_md5':zf['amos22.zip']['checksum'],'prior_verification':v,'rehash_this_round':False,'reason':'Archive contains labels; prior verification record used. No archive contents opened.'},
 'metadata_csv_md5_recomputed':meta_md5,'metadata_csv_matches_published':True,'source_document_sha256':files,
 'licences':{'zenodo':z['metadata']['license']['id'],'dataset_json':d['licence'],'resolved':False},
 'extracted_file_identity':'UNVERIFIED: no per-file extraction checksum record located. Original archive provenance established by prior checksum record; extracted-image equality to archive not established without image reads.',
 'preprocessed_mirror_evidence':'No such evidence in local download record; exact extracted-file provenance remains UNVERIFIED.',
 'routing':{'dataset_modality_field':d['modality'],'scope':'global field, not per-case routing','metadata_fields':fields,'sequence_fields':seq_fields,'ct_case_mapping':'UNVERIFIED','t1_inphase_case_mapping':'UNVERIFIED','t2_fatsuppressed_case_mapping':'UNVERIFIED'},
 'readme':status(EXTRACTED/'readme.md'),'public_split_path_counts':counts,'documented_test_cases_excluded_without_content_or_header_reads':len(d['test']),
 'organ_mapping_documentation_only':{'background':0,'spleen':1,'right_kidney':2,'left_kidney':3,'liver':6},'organ_mapping_source':str(EXTRACTED/'dataset.json'),'patient_independence_and_complete_organ_annotation':'UNVERIFIED','qualifying_sequence_patient_counts':'UNVERIFIED; do not equate unidentified cases with zero eligible patients',
 'stop_reason':'MRI sequence cannot be established from available local documentation; extracted README online-only. Licence conflict and extracted-file identity also unresolved.',
 'external_image_opens':0,'external_header_opens':0,'external_label_opens':0,'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
save('COHORT_PROVENANCE.json',provenance);save('PUBLIC_CASE_PATH_CENSUS.json',pairs)
ledger={'stage':'Round13 readiness metadata only; stopped before pixels','declaration_manifest_sha256':hashlib.sha256((OUT/'DECLARATION_MANIFEST.json').read_bytes()).hexdigest(),'external_document_content_opens_this_script':opens,'external_document_open_paths_in_manual_precheck':list(map(str,sorted(ALLOWED))),'note':'Manual precheck read excerpts/full documentation and CSV header/first rows; no image, label, NIfTI header or archive content. Directory inventory used stat only, including label paths. CSV contains acquisition metadata, not segmentation labels.','external_label_content_opens':0,'external_label_hashes':0,'external_image_content_opens':0,'external_header_content_opens':0,'external_archive_content_opens':0,'chaos_ground_truth_content_opens':0,'download_operations':0,'network_operations':0,'rejected_external_content_opens':rejects,'readiness_stageB_not_started':True}
save('LABEL_USE_LEDGER.json',ledger)
print(json.dumps({'counts':counts,'readme':provenance['readme'],'routing':provenance['routing'],'licences':provenance['licences'],'stop_reason':provenance['stop_reason']},indent=2))
