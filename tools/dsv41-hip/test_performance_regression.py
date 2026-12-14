import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from performance_regression import ORIGINAL,ORIGINAL_CONFIG,compare_snapshots,critical,cumulative,direction,interval,student_cdf

class RegressionTests(unittest.TestCase):
 def test_one_run_cannot_claim_improvement(self):
  self.assertEqual(direction(interval([.01])),'insufficient independent runs')
 def test_repeated_positive_run_effects_can_qualify_a_small_gain(self):
  result=interval([.007,.0075,.008,.0072])
  self.assertEqual(result['clusters'],4)
  self.assertEqual(direction(result),'improvement')
 def test_negative_effects_are_regressions(self):
  self.assertEqual(direction(interval([-.01,-.011,-.0105,-.0102])),'regression')
 def test_student_quantiles_and_stage_adjustment(self):
  for df,expected in ((1,12.706204736),(3,3.182446305),(7,2.364624252)):
   self.assertAlmostEqual(critical(df,.95),expected,places=7)
   self.assertAlmostEqual(student_cdf(expected,df),.975,places=8)
  r=interval([.007,.0075,.008,.0072])
  self.assertLess(r['stage_adjusted_ci_percent'][0],r['ci95_percent'][0])
 def test_variable_signs_remain_inconclusive(self):
  self.assertEqual(direction(interval([-.01,.01])),'inconclusive')


class SnapshotTests(unittest.TestCase):
 def sample(self):
  return dict(original_reference=ORIGINAL,candidate_native='old',cases=[dict(tokens=32768,workload_fingerprints=[['frozen','bytes',20261205]],modes={m:dict(median_tps=100,median_ttft=10)for m in('dma_off','dma_on')},comparisons={'original_to_'+m:dict(throughput=dict(percent=10))for m in('dma_off','dma_on')})])
 def test_detects_potential_regression_without_overclaiming_causality(self):
  a=self.sample();b=copy.deepcopy(a);b['candidate_native']='new';b['cases'][0]['modes']['dma_on']['median_tps']=99
  r=compare_snapshots(a,b);self.assertTrue(r['cases'][1]['potential_regression']);self.assertIn('not a causal regression proof',r['qualification'])
 def test_rejects_moving_original_or_unmatched_inputs(self):
  a=self.sample();b=copy.deepcopy(a);b['original_reference']='new-baseline'
  with self.assertRaises(ValueError):compare_snapshots(a,b)
  b=copy.deepcopy(a);b['cases'][0]['workload_fingerprints']=[['different','bytes',0]]
  with self.assertRaises(ValueError):compare_snapshots(a,b)
  b=copy.deepcopy(a);b['measurement_protocol']='first-full-request-per-restart/v1'
  with self.assertRaises(ValueError):compare_snapshots(a,b)


class OfflineEvidenceTests(unittest.TestCase):
 def fixture(self,root,run,candidate='historical-candidate'):
  for d in ('results','receipts'):(root/d).mkdir(exist_ok=True)
  proof=dict(original_commit=ORIGINAL,original_config_sha256=ORIGINAL_CONFIG,candidate_commit=candidate)
  summary=dict(original_reference=ORIGINAL,latest_native=candidate,exact_generated_ids=True,full_final_vocabulary_equal=True,sizes=[4096],reps=1,artifacts={h:proof for h in('andromeda','vivian')})
  (root/'results'/(run+'-summary.json')).write_text(json.dumps(summary))
  (root/'receipts'/(run+'-window.json')).write_text(json.dumps(dict(finished=True,restored=True)))
  for mode,rate in (('original',100),('dma_off',110),('dma_on',120)):
   for rep in (0,1):
    row=dict(mode=mode,prompt_tokens=4096,cached_tokens=0,uncached_tokens=4096,source_commit=ORIGINAL if mode=='original'else candidate,
     extras=dict(tensorfold=dict(token_ids=[1,2])),token_ids_sha256=hashlib.sha256(json.dumps([1,2]).encode()).hexdigest(),warmup=rep==0,repetition=rep,input_sha256='input',fixture_sha256='fixture',seed=1,engine_prefill_tps=rate,ttft_seconds=4096/rate)
    (root/'results'/f'{run}-{mode}-4096-{rep}.json').write_text(json.dumps(row))
 def test_replays_historical_native_without_live_workspace(self):
  with tempfile.TemporaryDirectory()as d:
   root=Path(d);self.fixture(root,'first');self.fixture(root,'second')
   r=cumulative(['first','second'],root)
   self.assertEqual(r['candidate_native'],'historical-candidate');self.assertEqual(r['cases'][0]['modes']['dma_on']['samples'],2)
   self.assertAlmostEqual(r['cases'][0]['comparisons']['original_to_dma_on']['throughput']['percent'],20)
 def test_rejects_mixed_native_and_failed_recovery(self):
  with tempfile.TemporaryDirectory()as d:
   root=Path(d);self.fixture(root,'first');self.fixture(root,'second','different-candidate')
   with self.assertRaises(AssertionError):cumulative(['first','second'],root)
   (root/'receipts/first-window.json').write_text(json.dumps(dict(finished=True,restored=False)))
   with self.assertRaises(AssertionError):cumulative(['first'],root)
 def test_rejects_cache_hits_or_mismatched_raw_source(self):
  for key,value in (('cached_tokens',1),('source_commit','wrong-native')):
   with tempfile.TemporaryDirectory()as d:
    root=Path(d);self.fixture(root,'first');p=root/'results/first-dma_on-4096-1.json';r=json.loads(p.read_text());r[key]=value;p.write_text(json.dumps(r))
    with self.assertRaises(AssertionError):cumulative(['first'],root)

if __name__=='__main__':unittest.main()
