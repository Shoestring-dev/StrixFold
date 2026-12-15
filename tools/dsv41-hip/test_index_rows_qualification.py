import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from index_rows_qualification import verify_logs
from research_window import Window, TOOLS
from index_microbench import require_idle_gpu
from dma_gain_trial import exact_output_key


class IndexRowsProofTest(unittest.TestCase):
    def test_exact_output_requires_complete_actual_token_ids(self):
        ids = [42, 7]
        row = dict(input_sha256='fixture', token_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                   extras={'tensorfold': {'token_ids': ids}}, usage={'completion_tokens': 2})
        self.assertEqual(exact_output_key(row), ('fixture', row['token_ids_sha256']))
        for missing in (None, [], [42], [42, True], [42, -1]):
            bad = dict(row, extras={'tensorfold': {'token_ids': missing}})
            with self.subTest(ids=missing), self.assertRaises(RuntimeError):
                exact_output_key(bad)
        for bad in (dict(row, token_ids_sha256=None), dict(row, usage={}), dict(row, input_sha256='')):
            with self.assertRaises(RuntimeError):
                exact_output_key(bad)

    def logs(self, mode='1', path='bulk_dmabuf'):
        return [f'traffic_submitted phase=prompt_index path={path} calls=1 bytes=4194304\n' +
                (f'prefill_index_rows verified: rank={rank} layer=2 start=65536 rows=2048 indices=1048576\n'
                 if mode == 'check' else '') for rank in (0, 1)]

    def test_route_and_check_proof(self):
        self.assertEqual(verify_logs(self.logs(), '1', [131072])[0]['bytes'], 4194304)
        self.assertEqual(verify_logs(self.logs('check'), 'check', [131072])[1]['exact_index_checks'], 1)
        self.assertEqual(verify_logs(['', ''], '0', [131072])[0]['calls'], 0)
        self.assertEqual(verify_logs(['', ''], '1', [4096])[0]['calls'], 0)

    def test_rejects_false_or_incomplete_optimization_claims(self):
        cases = [(self.logs(path='rdma'), '1'), (self.logs(path='tcp_fallback'), '1'),
                 (['', ''], '1'), (self.logs(), '0'), (self.logs(), 'check'),
                 (self.logs('check'), '1'), ([self.logs()[0], ''], '1'),
                 ([self.logs()[0] + 'prefill index rows mismatch', self.logs()[1]], '1')]
        for logs, mode in cases:
            with self.subTest(mode=mode, logs=logs), self.assertRaises(ValueError):
                verify_logs(logs, mode, [131072])

    def test_matching_candidate_launcher_keeps_immutable_recovery_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'receipts').mkdir()
            (root/'config').mkdir()
            config = root/'config/candidate.conf'
            config.write_text('')
            launcher = root/'deploy/candidate/tools/dsv41-hip'
            launcher.mkdir(parents=True)
            (launcher/'first_light.sh').write_text('# not executed by this test\n')
            w = Window('test', root=root, check=False, watch=False)
            w.path.write_text(json.dumps(dict(private_runs=[])))
            w.run = Mock()
            w.start(config, 'test-private', launcher=launcher)
            self.assertEqual(w.run.call_args.args[3], launcher)
            w.stop(config, 'test-private')
            self.assertEqual(w.run.call_args.args[3], TOOLS)
            self.assertEqual(json.loads(w.path.read_text())['private_runs'], [])
            with self.assertRaises(ValueError):
                w.start(config, 'bad', launcher=root/'config')


class IdleGpuTest(unittest.TestCase):
    def test_lock_does_not_authorize_running_beside_a_resident_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);device=root/'device';proc=root/'proc'
            device.mkdir();proc.mkdir();(proc/'meminfo').write_text('MemAvailable: 12582912 kB\n')
            used=device/'mem_info_gtt_used';used.write_text(str(105*2**30))
            with self.assertRaises(RuntimeError):require_idle_gpu(device,proc)
            used.write_text('0');self.assertEqual(require_idle_gpu(device,proc)['gtt_bytes'],0)
            process=proc/'123';process.mkdir();(process/'exe').symlink_to('/unused/tf-dsv41-lanes')
            with self.assertRaises(RuntimeError):require_idle_gpu(device,proc)
            (process/'exe').unlink();(proc/'meminfo').write_text('MemAvailable: 1024 kB\n')
            with self.assertRaises(RuntimeError):require_idle_gpu(device,proc)
            used.unlink()
            with self.assertRaises(OSError):require_idle_gpu(device,proc)


if __name__ == '__main__':
    unittest.main()
