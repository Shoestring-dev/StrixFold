"""Live-state identity tests use synthetic records; no GPU or real lifecycle calls."""
import base64
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import live_state as ls


class LiveStateTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.home())
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'baseline.json'
        self.body = b'TF_COLL_BULK=rdma_dmabuf\n'
        host = dict(available_bytes=12 * 2**30, config_b64=base64.b64encode(self.body).decode(),
                    config_sha256=hashlib.sha256(self.body).hexdigest(), commit='tested',
                    kit_sha256='kit', binary_sha256='binary', bulk_env={'TF_COLL_BULK': 'rdma_dmabuf'},
                    original_config_sha256='original', original_current='original-link',
                    source_head='source', source_branch='branch', source_status='local-patch')
        self.hosts = {name: copy.deepcopy(host) for name in ('andromeda', 'vivian')}
        self.health = dict(model='model', context_length=1046510, max_batch_size=8,
                           status='ok', warming=False, live=dict(connections=0, waiting=0))

    def capture(self):
        with patch.object(ls, 'current', return_value=(self.hosts, self.health)), patch.object(ls.subprocess, 'run'):
            return ls.capture(self.path)

    def test_snapshot_contains_no_config_contents_and_preserves_exact_bytes(self):
        s = self.capture()
        self.assertEqual(Path(s['recovery_config']).read_bytes(), self.body)
        self.assertNotIn('config_b64', self.path.read_text())
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(Path(s['recovery_config']).stat().st_mode & 0o777, 0o600)

    def test_busy_capture_is_refused_before_writing(self):
        self.health['live']['connections'] = 1
        with patch.object(ls, 'current', return_value=(self.hosts, self.health)):
            with self.assertRaisesRegex(RuntimeError, 'busy'):
                ls.capture(self.path)
        self.assertFalse(self.path.exists())

    def test_low_memory_capture_refused(self):
        self.hosts['vivian']['available_bytes'] = 7 * 2**30
        with patch.object(ls, 'current', return_value=(self.hosts, self.health)):
            with self.assertRaisesRegex(RuntimeError, '8GiB'):
                ls.capture(self.path)
        self.assertFalse(self.path.exists())

    def test_recovery_checks_actual_mode_binary_and_original_source(self):
        self.capture()
        for key, value in [('bulk_env', {'TF_COLL_BULK': 'legacy'}), ('binary_sha256', 'other'), ('source_status', '')]:
            altered = copy.deepcopy(self.hosts)
            altered['andromeda'][key] = value
            with patch.object(ls, 'current', return_value=(altered, self.health)):
                with self.assertRaisesRegex(RuntimeError, key):
                    ls.verify(self.path)

    def test_ready_recovery_allows_new_user_requests(self):
        self.capture()
        self.health['live']['connections'] = 2
        with patch.object(ls, 'current', return_value=(self.hosts, self.health)):
            self.assertTrue(ls.verify(self.path)['passed'])

    def test_object_integrity_checks_bytes_instead_of_only_the_manifest(self):
        root = Path(self.temp.name)
        obj = root/'kernel.hsaco'
        obj.write_bytes(b'original')
        manifest = root/'manifest.json'
        manifest.write_text(json.dumps(dict(objects=[dict(file=obj.name, bytes=8,
            sha256=hashlib.sha256(obj.read_bytes()).hexdigest())])))
        scope = dict(json=json, hashlib=hashlib)
        exec(ls.KIT_CHECK, scope)
        scope['check_kit'](manifest)
        obj.write_bytes(b'modified')
        with self.assertRaisesRegex(RuntimeError, 'integrity mismatch'):
            scope['check_kit'](manifest)


if __name__ == '__main__':
    unittest.main()
