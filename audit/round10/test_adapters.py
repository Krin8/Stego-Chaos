from runtime import *
install('synthetic_tests')
import unittest
import numpy as np
from types import SimpleNamespace
from geometry_labels import *
class Tests(unittest.TestCase):
 def test_all_eight_orientations_and_roundtrip(self):
  a=np.arange(35).reshape(5,7)
  for trans in (False,True):
   for sx in (-1,1):
    for sy in (-1,1):
     iop=[0,sy,0,sx,0,0] if trans else [sx,0,0,0,sy,0]
     rule=orientation(iop);raw=a.copy()
     if sx<0:raw=np.flip(raw,1)
     if sy<0:raw=np.flip(raw,0)
     if trans:raw=raw.T
     np.testing.assert_array_equal(canonical(raw,rule),a)
     np.testing.assert_array_equal(native(canonical(raw,rule),rule),raw)
 def test_bad_orientation_rejected(self):
  for v in ([],[1,0,0,1,0,0],[1,0,0,0,.98,.2],[1,0,0,0,0,1],[float('nan')]*6):
   with self.assertRaises(ValueError):orientation(v)
 def test_laterality_and_ignore(self):
  a=np.array([[126,0,189],[63,252,255]],dtype=np.uint8)
  m,v=map_ids(a,{'liver':[63],'right_kidney':[126],'left_kidney':[189],'spleen':[252]},ignore=[255])
  self.assertTrue(m['right_kidney'][0,0]);self.assertTrue(m['left_kidney'][0,2]);self.assertFalse(v[1,2])
  rule=orientation([-1,0,0,0,-1,0]);b=canonical(np.flip(a,(0,1)),rule)
  np.testing.assert_array_equal(b,a)
 def test_ids_rejected(self):
  for a,m,bg,ig in [(np.array([7]),{'liver':[1]},[0],[]),(np.array([1]),{'liver':[1],'spleen':[1]},[0],[]),(np.array([1]),{'liver':[1]},[1],[]),(np.array([1]),{'liver':[1]},[0],[1]),(np.array([1.]),{'liver':[1]},[0],[])]:
   with self.assertRaises(ValueError):map_ids(a,m,bg,ig)
 def test_sequence_rules(self):
  rules=[dict(sequence='T1DUAL',equals={'SeriesDescription':'T1 in phase'}),dict(sequence='T2SPIR',equals={'SeriesDescription':'T2 fat suppressed'})]
  self.assertEqual(sequence_from_metadata(SimpleNamespace(Modality='MR',SeriesDescription='T1 in phase'),rules),'T1DUAL')
  self.assertEqual(sequence_from_metadata(SimpleNamespace(Modality='MR',SeriesDescription='T2 fat suppressed'),rules),'T2SPIR')
  for description in ['unknown','T1 OutPhase']:
   with self.assertRaises(ValueError):sequence_from_metadata(SimpleNamespace(Modality='MR',SeriesDescription=description),rules)
  with self.assertRaises(ValueError):sequence_from_metadata(SimpleNamespace(Modality='MR',SeriesDescription='T1 in phase'),rules+rules)
if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
 (OUT/'UNIT_TESTS.json').write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),synthetic_only=True,real_labels_opened=0),indent=2)+'\n')
 raise SystemExit(not result.wasSuccessful())
