from common import *
x=read(OUT/'sd_recomputations.json');good=[];bad=[]
for r in x:
 (good if len(set(r['patient_ids']))==len(r['patient_ids']) else bad).append(r)
with (OUT/'sd_unique_patient_corrections.tsv').open('x') as f:
 f.write('source\tjson_path\tmetric\tpatients\tmean\tpopulation_sd\tsample_sd\n')
 for r in good:f.write('\t'.join(map(str,[r['file'],r['path'],r['metric'],','.join(r['patient_ids']),r['mean'],r['population_sd'],r['sample_sd']]))+'\n')
with (OUT/'SD_GROUP_VALIDATION.md').open('x') as f:f.write('# SD patient-identity validation\n\nProducer: sd_group_validation.py; source sd_recomputations.json. Four automatically discovered groups in audit/final_pipeline{,_n3}/summary.json combine repeated patients across methods/seeds. Their numeric SDs in the initial broad inventory are NOT patient-SD corrections and must not be quoted. They are excluded from sd_unique_patient_corrections.tsv. The remaining '+str(len(good))+' groups have unique patient IDs, but a unique producer link to each historical printed report remains necessary and may be UNVERIFIED. For the headline frozen baseline, frozen_patient_aggregation.json explicitly averages seeds within each patient before SD; it does not pool seeds as independent patients. No historical file changed.\n')
print('unique groups',len(good),'excluded mixed groups',len(bad))
