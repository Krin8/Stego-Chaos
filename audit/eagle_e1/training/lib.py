from pathlib import Path
import hashlib,json,sys,os,ast
P=Path(__file__).resolve().parent;G=P.parent;A=G.parent;ROOT=A.parent;PF=G/'preflight'
sys.path[:0]=[str(ROOT),str(G)]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
 MPLCONFIGDIR=str(P/'mpl'),TORCHINDUCTOR_CACHE_DIR=str(P/'torch_cache'))
def offline(event,args):
 if event=='socket.connect':raise PermissionError('E1 is offline')
sys.addaudithook(offline)
def sha(f):
 with Path(f).open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text())
def put(f,v):Path(f).write_text(json.dumps(v,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
def valid(f,h):
 if sha(f)!=h:raise ValueError('SHA-256 mismatch: '+str(f))
def seal(f):(f.parent/(f.stem+'.sha256')).write_text(sha(f)+'  '+f.name+'\n')
def verified(f):valid(f,(f.parent/(f.stem+'.sha256')).read_text().split()[0]);return read(f)
def config_check():
 d=verified(P/'launch.json')
 for path,h in d['files'].items():valid(ROOT/path,h)
def func(f,name,context):
 node=next(x for x in ast.parse(f.read_text()).body if getattr(x,'name',None)==name)
 ns=dict(context);exec(compile(ast.Module([node],[]),str(f),'exec'),ns);return ns[name]
taus=['0.50','0.40','0.30','0.25','0.20','0.15','0.10']
arms=['E1a','E1b','E1c'];steps=[0,100,200,300,500]
