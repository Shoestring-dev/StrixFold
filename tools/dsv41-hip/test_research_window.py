"""Recovery fault injection; no inference engine or GPU is touched."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import research_window as rw

class WindowTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        (self.root/'receipts').mkdir();(self.root/'config').mkdir()
        self.calls=[]
        def invoke(args,log,timeout,cwd=None,env=None,state=None):
            self.calls.append((args,env))
        self.invoke=patch.object(rw,'invoke',invoke);self.invoke.start();self.addCleanup(self.invoke.stop)

    def win(self,name='test'):
        return rw.Window(name,root=self.root,check=False,watch=False)

    def test_body_failure_recovers_and_propagates(self):
        w=self.win()
        with self.assertRaisesRegex(ValueError,'injected'):
            with w:
                w.start(self.root/'config/private.conf','private-1')
                raise ValueError('injected')
        self.assertTrue(json.loads(w.path.read_text())['restored'])
        self.assertEqual([a[-1]for a,e in self.calls if e],['down','up','down','up','status'])

    def test_partial_shutdown_still_recovers(self):
        def fail(args,log,timeout,cwd=None,env=None,state=None):
            self.calls.append((args,env))
            if env and env['TF_SERVE_CONF']==str(rw.PROD) and args[-1]=='down':raise RuntimeError('partial stop')
        with patch.object(rw,'invoke',fail):
            w=self.win()
            with self.assertRaisesRegex(RuntimeError,'partial stop'):
                with w:pass
        self.assertTrue(json.loads(w.path.read_text())['restored'])

    def test_deadline_stops_new_work_and_recovery_is_idempotent(self):
        w=self.win()
        with w:
            rw.update(w.path,work_deadline=time.monotonic()-1)
            with self.assertRaises(TimeoutError):w.run(['must-not-run'],'late')
        rw.recover(w.path)
        self.assertEqual(sum(bool(e)and a[-1]=='up'for a,e in self.calls),1)
        self.assertFalse(any(a==['must-not-run']for a,e in self.calls))

    def test_concurrent_controller_and_unowned_config_refused(self):
        with self.win('first')as w:
            other=self.win('other')
            with self.assertRaises(BlockingIOError):other.__enter__()
            with self.assertRaises(ValueError):w.start(rw.PROD,'invalid')

    def test_dead_controller_triggers_watchdog_recovery(self):
        w=self.win()
        rw.update(w.path,controller_pid=99999999,controller_start='none',shutdown_attempted=True,
                  work_deadline=time.monotonic()+60,restored=False,finished=False)
        with patch.object(rw,'recover')as r:
            rw.watchdog(w.path)
            r.assert_called_once_with(w.path)

    def test_pid_reuse_guard_never_kills_an_unmatched_child(self):
        p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        self.addCleanup(lambda: p.kill() if p.poll()is None else None)
        rw.terminate_owned({'child_pid':p.pid,'child_start':'wrong'})
        self.assertIsNone(p.poll())
        rw.terminate_owned({'child_pid':p.pid,'child_start':rw.pid_start(p.pid)})
        p.wait(timeout=5)
        self.assertNotEqual(p.returncode,0)

    def test_selected_dma_config_is_restored_instead_of_original_production(self):
        selected=self.root/'config/dma-on.conf'
        with rw.Window('selected',root=self.root,check=False,watch=False,recovery_config=selected):pass
        operations=[(e['TF_SERVE_CONF'],a[-1])for a,e in self.calls if e]
        self.assertEqual(operations,[(str(selected),'down'),(str(selected),'up'),(str(selected),'status')])

    def test_changed_recovery_config_never_starts_a_different_build(self):
        selected=self.root/'config/dma-on.conf';selected.write_text('changed')
        w=self.win('tampered')
        with self.assertRaisesRegex(RuntimeError,'Recovery snapshot config changed'):
            with w:
                rw.update(w.path,recovery_config=str(selected),baseline_snapshot='snapshot.json',baseline_config_sha256='wrong')
        state=json.loads(w.path.read_text())
        self.assertFalse(state['restored'])
        self.assertFalse(any(e and a[-1]=='up'for a,e in self.calls))

if __name__=='__main__':unittest.main()
