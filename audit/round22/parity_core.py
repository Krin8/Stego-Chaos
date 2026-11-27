"""Run the full parity harness on the common configurable arm path."""
import ast
from pathlib import Path
import core
p=Path(__file__).with_name('parity.py');tree=ast.parse(p.read_text())
replacement=ast.parse('''def pipeline(soft,images,boxes,thresholds,sigma_z=0,component_rule='size'):
 return np.stack([core.finish(core.fields(soft,images,boxes,oi,sigma_z),thresholds[org]['threshold'],component_rule) for oi,org in enumerate(['liver','spleen'])])
''').body[0]
class Harness(ast.NodeTransformer):
 def visit_FunctionDef(self,node):
  return replacement if node.name=='pipeline' else self.generic_visit(node)
 def visit_Constant(self,node):
  if isinstance(node.value,str):
   mapping={'parity_cases':'core_parity_cases','PARITY_INPUT_HASHES.json':'CORE_PARITY_INPUT_HASHES.json','PARITY_STOP.json':'CORE_PARITY_STOP.json','PARITY_SUMMARY.json':'CORE_PARITY_SUMMARY.json'}
   if node.value in mapping:return ast.copy_location(ast.Constant(mapping[node.value]),node)
  return node
exec(compile(ast.fix_missing_locations(Harness().visit(tree)),str(p),'exec'))
