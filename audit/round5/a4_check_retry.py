from common import *
import runpy,traceback
source=ROOT/'audit/final_pipeline_n3/segment_ct.py';tree=ast.parse(source.read_text());functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
loads=functions['load_artifact'];predict=functions['predict_features'];main=functions['main'];mapping_nodes=[];label_reads=[]
for node in ast.walk(tree):
 if isinstance(node,ast.Constant) and isinstance(node.value,str) and any(s in node.value.lower() for s in ['mapping','mask','label','naming','abstention']):mapping_nodes.append(dict(line=node.lineno,value=node.value))
# Verify effective dispatch is N3 metadata -> singleton liver_clusters; no fitted label mapping algorithm.
assign=[ast.unparse(n) for n in ast.walk(loads) if isinstance(n,ast.Assign)]
assert "meta['liver_clusters'] = [meta['liver_cluster']]" in assign
assert 'mapping_confusion' not in ast.unparse(loads)
assert 'linear_sum_assignment' not in source.read_text()
static=dict(timestamp=now(),source_sha256=sha(source),load_artifact_line=loads.lineno,predict_features_line=predict.lineno,n3_singleton_assignment=True,label_mapping_algorithm_in_source=False,mask_read_in_check_only='Image.open(ROOT / r[\'mask\']) at source line177',metadata_references=mapping_nodes,qualification='predict_features consumes liver_clusters supplied by caller. CLI load_artifact derives them from N3 liver_cluster; other callers (study.py) can and do supply label-derived mappings. Existing metadata retains historical mapping fields, unused by this CLI path.')
dump(OUT/'a4_retry_static.json',static)
reads=guard(labels=True)
# Preload the installed dependency while tempdir is still confined to round5.
import wandb
sys.argv=[str(source),'--check','--seed','0'];status='passed';error=None
try:runpy.run_path(str(source),run_name='__main__')
except BaseException as e:status='failed';error=repr(e);traceback.print_exc()
finally:dump(OUT/'a4_retry_result.json',dict(timestamp=now(),status=status,error=error,source_unchanged=sha(source)==static['source_sha256'],reads=reads,exception='A4 explicitly approved existing --check mask reads only',patients='From five fixed check_reference.json samples; exact files in reads'))
