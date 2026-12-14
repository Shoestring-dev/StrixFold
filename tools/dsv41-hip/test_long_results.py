import hashlib,json,tempfile,unittest
from pathlib import Path
from long_production_results import report,ORIGINAL,CANDIDATE,ORIGINAL_CONFIG

class LongEvidenceTests(unittest.TestCase):
 def fixture(self,root,modes=('original','dma_off','dma_on')):
  (root/'results').mkdir();(root/'receipts').mkdir()
  for mode,rate in zip(modes,(100,110,120)):
   run='long-production-test-'+mode;source=ORIGINAL if mode=='original'else CANDIDATE
   ids=[1,2];h=hashlib.sha256(json.dumps(ids).encode()).hexdigest();raw=run+'-request.json'
   row=dict(mode=mode,cached_tokens=0,prompt_tokens=120000,uncached_tokens=120000,source_commit=source,extras=dict(tensorfold=dict(token_ids=ids)),token_ids_sha256=h,input_sha256='frozen',fixture_sha256='fixture',seed=1,engine_prefill_tps=rate,ttft_seconds=120000/rate)
   proof=dict(original_commit=ORIGINAL,original_config_sha256=ORIGINAL_CONFIG,candidate_commit=CANDIDATE)
   summary=dict(run=run,original_reference=ORIGINAL,latest_native=CANDIDATE,tokens=120000,mode=mode,block=1,seed=1,source_commit=source,artifacts={p:proof for p in('andromeda','vivian')},request_file=raw,input_sha256='frozen',token_ids_sha256=h,vocabulary=dict(rows=120000,sha256='same'))
   (root/'results'/raw).write_text(json.dumps(row));(root/'results'/(run+'-summary.json')).write_text(json.dumps(summary));(root/'receipts'/(run+'-window.json')).write_text(json.dumps(dict(finished=True,restored=True)))
 def test_complete_block_reports_one_cold_observation_and_no_stage_claim(self):
  with tempfile.TemporaryDirectory()as d:
   root=Path(d);self.fixture(root);r=report(root);c=r['cases'][0]
   self.assertEqual(c['modes']['dma_on']['samples'],1)
   self.assertAlmostEqual(c['comparisons']['original_to_dma_on']['throughput']['percent'],20)
   self.assertNotIn('stage_adjusted_ci_percent',c['comparisons']['original_to_dma_on']['throughput'])
 def test_incomplete_block_is_retained_without_an_aggregate_comparison(self):
  with tempfile.TemporaryDirectory()as d:
   root=Path(d);self.fixture(root,('original',));r=report(root)
   self.assertEqual(r['cases'],[]);self.assertEqual(len(r['pending_blocks']),1)
 def test_cache_hits_and_wrong_vocabulary_are_rejected(self):
  for kind in('cache','vocabulary'):
   with tempfile.TemporaryDirectory()as d:
    root=Path(d);self.fixture(root)
    name='long-production-test-dma_on-'+('request'if kind=='cache'else'summary')+'.json';p=root/'results'/name;r=json.loads(p.read_text())
    if kind=='cache':r['cached_tokens']=1
    else:r['vocabulary']['sha256']='different'
    p.write_text(json.dumps(r))
    with self.assertRaises(AssertionError):report(root)

if __name__=='__main__':unittest.main()
