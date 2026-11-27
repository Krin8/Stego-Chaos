from common import *
import re
R=guard();paths=read(OUT/'source_paths.json');calls=[];reports=[];syntax=[]
for name in paths:
 p=ROOT/name
 if '/astra_layer_sweep_' in name:continue
 try:txt=p.read_text()
 except (OSError,UnicodeDecodeError):continue
 if p.suffix=='.py':
  try:t=ast.parse(txt)
  except SyntaxError:syntax.append(name);continue
  for n in ast.walk(t):
   if not isinstance(n,ast.Call):continue
   f=ast.unparse(n.func)
   if f.split('.')[-1] not in ['std','nanstd','pstdev','stdev','std_mean']:continue
   kw={k.arg:ast.unparse(k.value) for k in n.keywords};ddof=kw.get('ddof');classification='explicit sample' if ddof=='1' else 'explicit population' if ddof=='0' or f.endswith('pstdev') else 'torch default sample/correction: inspect' if f.startswith('torch.') else 'potential default population / receiver UNVERIFIED'
   calls.append(dict(file=name,line=n.lineno,call=ast.get_source_segment(txt,n),classification=classification,ddof=ddof,context=txt.splitlines()[max(0,n.lineno-3):n.end_lineno+1]))
 else:
  for i,l in enumerate(txt.splitlines(),1):
   if ('±' in l or '+/-' in l or 'population' in l.lower() or 'ddof' in l or 'pstdev' in l):reports.append(dict(file=name,line=i,text=l[:5000],reported_mean_sd_pairs=re.findall(r'([-+]?\d+(?:\.\d+)?)\s*(?:±|\+/-)\s*(\d+(?:\.\d+)?)',l),status='Requires producer/per-patient provenance; no blanket conversion applied'))
# Recalculate score SD from stored patient records; never open actual masks.
files=[]
for folder in [ROOT/'audit',ROOT/'experiments']:
 for base,ds,fs in os.walk(folder):
  ds[:]=[d for d in ds if Path(base)/d!=OUT and not d.startswith('astra_layer_sweep_') and d not in ['weights','mpl','.cache','__pycache__']]
  for n in fs:
   p=Path(base)/n
   if p.suffix=='.json' and p.stat().st_size<25000000 and any(t in n.lower() for t in ['score','result','metric','summary']) and 'phase0_label' not in n:files.append(p)
def flatten(x,prefix=''):
 out={}
 if isinstance(x,dict):
  for k,v in x.items():out.update(flatten(v,prefix+'/'+k))
 elif isinstance(x,(int,float)) and not isinstance(x,bool) and np.isfinite(x) and any(t in prefix.lower() for t in ['iou','dice']):out[prefix]=float(x)
 return out
recalc=[]
def visit(x,path,file):
 if isinstance(x,dict):
  pat=x.get('patients')
  if isinstance(pat,dict) and len(pat)>1 and all(isinstance(v,dict) for v in pat.values()):
   items=list(pat.items())
  elif isinstance(pat,list) and len(pat)>1 and all(isinstance(v,dict) and ('patient' in v or 'patient_id' in v) for v in pat):items=[(str(v.get('patient',v.get('patient_id'))),v) for v in pat]
  else:items=[]
  if items:
   flats=[]
   for pid,v in items:
    z=flatten(v)
    if all(k in v for k in ['tp','fp','fn']):
     tp,fp,fn=v['tp'],v['fp'],v['fn'];z.update(derived_iou=tp/max(1,tp+fp+fn),derived_dice=2*tp/max(1,2*tp+fp+fn))
    flats.append((pid,z))
   keys=set.intersection(*(set(z) for _,z in flats))
   for key in sorted(keys):
    if any(part in key.split('/') for part in ['sd','std','min','max']):continue
    values=[z[key] for _,z in flats];a=np.asarray(values);recalc.append(dict(file=file,path=path+'/patients',metric=key,patient_ids=[pid for pid,_ in flats],values=values,n=len(a),mean=float(a.mean()),population_sd=float(a.std(ddof=0)),sample_sd=float(a.std(ddof=1)),label_use='Stored historical per-patient scores/counts only'))
  for k,v in x.items():visit(v,path+'/'+str(k),file)
 elif isinstance(x,list):
  for j,v in enumerate(x):visit(v,path+'/'+str(j),file)
for p in files:
 try:visit(read(p),'',str(p.relative_to(ROOT)))
 except (ValueError,KeyError,TypeError):pass
dump(OUT/'sd_code_locations.json',calls);dump(OUT/'sd_report_mentions.json',reports);dump(OUT/'sd_recomputations.json',recalc);dump(OUT/'sd_scope.json',dict(files_scanned=paths,metric_files=[str(p.relative_to(ROOT)) for p in files],syntax_failures=syntax,reads=R,limitations='Static scope excludes environment/vendor directories and files>=5MB; report occurrences are inventoried, but without producer links a particular printed SD cannot be proved affected. Recomputed patient-score observations are not silently substituted for across-seed, pixel, channel or algorithmic zscore SD.'))
print('SD calls',len(calls),'report mentions',len(reports),'recomputed groups',len(recalc))
