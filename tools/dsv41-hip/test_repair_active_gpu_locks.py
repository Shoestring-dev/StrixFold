"""Host-only guards for the approval-dependent current-production restart. No lifecycle runs."""
import base64
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import repair_active_gpu_locks as repair


class RepairGuardsTest(unittest.TestCase):
    def setUp(self):
        self.frozen = json.loads((repair.SOURCE / 'tools/dsv41-hip/evidence/dma-gains-20261206/artifact/NATIVE-SHA256.json').read_text())
        self.raw = b'DEPLOY=dma-adaptive-cadence-v1\n'
        self.hosts = {}
        for host, rank in (('andromeda', 1), ('vivian', 0)):
            binary = 'tensorfold-native' if rank == 0 else 'tf-dsv41-lanes'
            self.hosts[host] = dict(rank=rank, config_sha256=hashlib.sha256(self.raw).hexdigest(),
                config_b64=base64.b64encode(self.raw).decode(), run='/test/run/current-7c',
                commit=repair.ACTIVE, loaded_deploy=repair.ACTIVE, engine=dict(alive=True),
                loaded_conf=hashlib.sha256(self.raw).hexdigest(),
                binary_sha256=self.frozen['native-hip/bin/' + binary],
                kit_sha256=self.frozen['native-hip/share/tensorfold/hip/gfx1151/dsv41/manifest.json'],
                lock=dict(alive=False), gpu_lock_owned=False, gpu_lock_owners=[],
                available_bytes=12 * 2**30, gtt_bytes=107 * 2**30, listeners={'8181': False})
        self.health = dict(status='ok', warming=False, live=dict(connections=0, waiting=0),
                           model='fixture', context_length=1046510, max_batch_size=8)

    def test_only_healthy_idle_known_build_with_absent_helpers_can_be_repaired(self):
        repair.validate(self.hosts, self.health, self.frozen)
        for key, bad in (('commit', 'other'), ('binary_sha256', 'other'), ('kit_sha256', 'other'),
                         ('loaded_conf', 'other'), ('loaded_deploy', 'other'),
                         ('gpu_lock_owners', [123]), ('gpu_lock_owned', True),
                         ('lock', dict(alive=True)), ('available_bytes', 7 * 2**30),
                         ('gtt_bytes', 0), ('listeners', {'8181': True}),
                         ('engine', dict(alive=False)), ('run', '/test/run/different')):
            changed = copy.deepcopy(self.hosts)
            changed['andromeda'][key] = bad
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                repair.validate(changed, self.health, self.frozen)
        for live in (dict(connections=1, waiting=0), dict(connections=0, waiting=1)):
            with self.assertRaises(RuntimeError):
                repair.validate(self.hosts, dict(self.health, live=live), self.frozen)

    def test_prepare_writes_private_snapshot_without_starting_or_stopping_anything(self):
        with tempfile.TemporaryDirectory(dir=Path.home()) as directory:
            root = Path(directory)
            (root/'receipts').mkdir()
            with patch.object(repair.rw, 'W', root), \
                 patch.object(repair, 'read_live', return_value=(self.hosts, self.health)), \
                 patch.object(repair.subprocess, 'run') as remote, \
                 patch.object(repair.rw, 'lifecycle') as lifecycle:
                snapshot = repair.prepare()
                saved = json.loads(snapshot.read_text())
                config = Path(saved['recovery_config'])
                self.assertEqual(config.read_bytes(), self.raw)
                self.assertEqual(config.stat().st_mode & 0o777, 0o600)
                self.assertEqual(snapshot.stat().st_mode & 0o777, 0o600)
                self.assertTrue(all('config_b64' not in h for h in saved['hosts'].values()))
                self.assertEqual(remote.call_args.kwargs['input'], self.raw)
                lifecycle.assert_not_called()
                with self.assertRaises(FileExistsError):
                    repair.private_write(config, b'overwrite')

    def test_restart_rejects_expired_or_unowned_snapshot_before_any_lifecycle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'receipts').mkdir()
            snapshot = root/'receipts/old.json'
            snapshot.write_text(json.dumps(dict(schema='strixfold-live-state/1',
                purpose='repair-current-7c-locks-only',
                created_utc=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=10)).isoformat())))
            with patch.object(repair.rw, 'W', root), patch.dict(os.environ, {'TMUX': 'fixture'}), \
                 patch.object(repair, 'read_live') as inspect, patch.object(repair.subprocess, 'Popen') as start:
                with self.assertRaisesRegex(RuntimeError, 'fresh snapshot'):
                    repair.restart(snapshot)
                with self.assertRaisesRegex(RuntimeError, 'freshly prepared'):
                    repair.restart(root/'unowned.json')
                inspect.assert_not_called()
                start.assert_not_called()


if __name__ == '__main__':
    unittest.main()
