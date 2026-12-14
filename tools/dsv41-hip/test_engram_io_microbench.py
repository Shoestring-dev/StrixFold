"""Actual-file regressions for aligned direct reads and byte restoration."""
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import unittest
import sys

BINARY = Path(sys.argv.pop(1)).resolve() if len(sys.argv)>1 and not sys.argv[1].startswith('-') else None

class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.table = self.root/'table'
        self.bw,self.bs,self.rw,self.rs,self.nr = 664, 17003, 256, 8, 61
        data = random.Random(20261204).randbytes(self.bs+self.nr*self.rs)
        self.table.write_bytes(data)
        self.ids = [0,13,14,60,0,2,13,59]
        self.idfile=self.root/'ids';self.idfile.write_bytes(struct.pack('<8q',*self.ids))
        self.expected = b''.join(data[self.bw+i*self.rw:self.bw+(i+1)*self.rw] for i in self.ids)
        self.expected += b''.join(data[self.bs+i*self.rs:self.bs+(i+1)*self.rs] for i in self.ids)

    def command(self, mode='buffered', policy='normal'):
        return [str(BINARY),str(self.table),str(self.bw),str(self.rw),str(self.table),str(self.bs),str(self.rs),str(self.nr),str(self.idfile),'2',policy,'original,sorted,dedup,striped', '--io-mode',mode,'--latency','--verify-buffered']

    def test_exact_shared_separate_and_direct_partial_eof(self):
        for mode in ('buffered','direct'):
            for policy in ('normal','normal-separate'):
                with self.subTest(mode=mode,policy=policy):
                    output=self.root/(mode+policy)
                    r=subprocess.run(self.command(mode,policy)+['--dump-output',str(output)],capture_output=True,text=True)
                    if r.returncode and mode=='direct' and ('errno=22'in r.stderr or'errno=95'in r.stderr):
                        self.skipTest('Temporary filesystem does not support aligned O_DIRECT')
                    self.assertEqual(r.returncode,0,r.stderr)
                    self.assertEqual(output.read_bytes(),self.expected)
                    records=[json.loads(l)for l in r.stdout.splitlines()]
                    self.assertEqual(len(records),4)
                    self.assertEqual(len({r['output_fnv64']for r in records}),1)
                    self.assertTrue(all(r['verified_buffered_after_timing'] for r in records))
                    self.assertTrue(all(r['latency_p99_ns_upper']>=r['latency_p50_ns_upper']>0 for r in records))

    def test_truncation_and_invalid_ids_fail(self):
        self.table.write_bytes(self.table.read_bytes()[:-1])
        for mode in ('buffered','direct'):
            r=subprocess.run(self.command(mode),capture_output=True,text=True)
            self.assertNotEqual(r.returncode,0)
            self.assertIn('pread failed',r.stderr)
        self.idfile.write_bytes(struct.pack('<q',self.nr))
        r=subprocess.run(self.command(),capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0)
        self.assertIn('id out of bounds',r.stderr)

    def test_never_overwrites_existing_output_or_table(self):
        r=subprocess.run(self.command()+['--dump-output',str(self.table)],capture_output=True,text=True)
        self.assertNotEqual(r.returncode,0)
        self.assertIn('must be new',r.stderr)
        self.assertEqual(len(self.table.read_bytes()),self.bs+self.nr*self.rs)

    def test_legacy_cli_unchanged_and_latency_off(self):
        cmd=self.command()[:12]
        r=subprocess.run(cmd,capture_output=True,text=True,check=True)
        records=[json.loads(l)for l in r.stdout.splitlines()]
        self.assertTrue(all(x['io_mode']=='buffered' and not x['latency_enabled']for x in records))

if __name__=='__main__':
    if BINARY is None:raise SystemExit('Pass compiled replay binary as first argument')
    unittest.main()
