"""Check confidence clustering and provenance guards without GPU/service access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import static_gain_suite as suite


class ConfirmationReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.w=Path(self.tmp.name)
        for name in ('receipts','results'):
            (self.w/name).mkdir()
        self.patch=patch.object(suite,'W',self.w)
        self.patch.start();self.addCleanup(self.patch.stop)

    def window(self,name,reps,gain):
        (self.w/'receipts'/(name+'-window.json')).write_text(json.dumps(dict(finished=True,restored=True,recovery_errors=[])))
        (self.w/'results'/(name+'-summary.json')).write_text(json.dumps(dict(exact_tokens=True,full_logits_equal=True,tiles=2,tokens=32768)))
        for block,mode in enumerate(('A','B','B','A')):
            for rep in range(reps+1):
                row=dict(cached_tokens=0,native_commit=suite.BASE if mode=='A'else suite.CANDIDATE,
                         mode=mode,seed=20261205+block//2,fixture_sha256='frozen',token_ids_sha256='exact',
                         warmup=rep==0,repetition=rep,engine_prefill_tps=1700*(1+gain if mode=='B'else 1),
                         ttft_seconds=32768/(1700*(1+gain if mode=='B'else 1)))
                (self.w/'results'/f'{name}-block{block}-{mode}-{rep}.json').write_text(json.dumps(row))
        return name

    def test_repeated_requests_are_not_independent_confidence_clusters(self):
        names=[self.window('initial',3,.009)]+[self.window('extra'+str(i),1,g)for i,g in enumerate((.008,.0085,.0095))]
        r=suite.report(names)
        self.assertEqual(r['paired_observations'],12)
        self.assertEqual(r['clusters'],4)
        self.assertEqual(r['summary']['A']['samples'],12)
        self.assertTrue(r['speed_gain_qualified'])
        self.assertLess(r['stage_adjusted_ci_percent'][0],r['ci95_window_percent'][0])

    def test_variable_window_effects_remain_inconclusive(self):
        names=[self.window('window'+str(i),1,g)for i,g in enumerate((-.01,.01,-.02,.02))]
        self.assertFalse(suite.report(names)['speed_gain_qualified'])

    def test_precheckpoint_report_cannot_qualify_speed(self):
        names=[self.window('window'+str(i),1,g)for i,g in enumerate((.008,.009,.0085))]
        self.assertFalse(suite.report(names)['speed_gain_qualified'])

    def test_cache_or_fixture_change_is_rejected(self):
        names=[self.window('first',1,.008),self.window('second',1,.009)]
        p=self.w/'results/second-block1-B-1.json';r=json.loads(p.read_text());r['cached_tokens']=1;p.write_text(json.dumps(r))
        with self.assertRaisesRegex(RuntimeError,'Cache/native/mode'):
            suite.report(names)
        r['cached_tokens']=0;r['fixture_sha256']='changed';p.write_text(json.dumps(r))
        with self.assertRaisesRegex(RuntimeError,'Changed fixture'):
            suite.report(names)

    def test_failed_recovery_cannot_enter_confirmation(self):
        name=self.window('failed',1,.009)
        (self.w/'receipts'/(name+'-window.json')).write_text(json.dumps(dict(finished=True,restored=False)))
        with self.assertRaisesRegex(RuntimeError,'Unclean recovery'):
            suite.report([name])

if __name__=='__main__':unittest.main()
