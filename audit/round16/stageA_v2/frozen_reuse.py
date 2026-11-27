"""Reuse frozen naming source statements without executing its top-level run."""
import ast, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
NAMING=ROOT/'audit/naming/stage_a.py'
SEGMENT=ROOT/'audit/final_pipeline/segment_ct.py'
REUSED={}
def source_block(path,start,end,key):
    source=path.read_text();lines=source.splitlines(keepends=True);text=''.join(lines[start-1:end]);REUSED[key]={'source':str(path),'first_line':start,'last_line':end,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'verbatim_sha256':hashlib.sha256(text.encode()).hexdigest()};return text
# Statements remain verbatim; AST extraction removes only enclosing control flow.
def statement(predicate,key):
    source=NAMING.read_text();node=next(n for n in ast.walk(ast.parse(source)) if predicate(n))
    source_block(NAMING,node.lineno,node.end_lineno,key)
    return compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(NAMING),'exec')
ns={'np':np}
tree=ast.parse(SEGMENT.read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='distances')
source_block(SEGMENT,node.lineno,node.end_lineno,'distances')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(SEGMENT),'exec'),ns)
distances=ns['distances']
NEAREST=statement(lambda n:isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='nearest[c]','nearest_full_sort')
SUM_COUNT=statement(lambda n:isinstance(n,ast.AugAssign) and ast.unparse(n.target)=='sums[c, 0]','N2_count')
SUM_GEOM=statement(lambda n:isinstance(n,ast.AugAssign) and ast.unparse(n.target)=='sums[c, 1:]','N2_geometry_sum')
def update_nearest(nearest,c,d,body_tokens,i):
    exec(NEAREST,{'np':np,'nearest':nearest,'c':c,'d':d,'body_tokens':body_tokens,'i':i})
def update_sums(sums,c,geom,i,use):
    env={'np':np,'sums':sums,'c':c,'geom':geom,'i':i,'use':use};exec(SUM_COUNT,env);exec(SUM_GEOM,env)
