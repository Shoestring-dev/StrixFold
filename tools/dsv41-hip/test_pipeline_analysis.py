"""Reject incomplete trace files and preserve union/intersection accounting."""
import tempfile
from pathlib import Path
import unittest
import analyze_pipeline as a

class AnalysisTest(unittest.TestCase):
 def test_corrupt_or_partial_records_refused(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'trace'
   for data in (b'wrong',b'TFPT0001x',b'TFPT0001'+a.LAYOUT.pack(1,0,64,0,0,0,0,1)):
    p.write_bytes(data)
    with self.assertRaises(ValueError):a.decode(p,0)
   p.write_bytes(b'TFPT0001'+a.LAYOUT.pack(100,1,64,0,4,0,0,1))
   self.assertEqual(a.decode(p,0)[0]['kind'],'gather_begin')
   with self.assertRaises(ValueError):a.decode(p,1)
 def test_partial_producer_event_keeps_existing_event_numbers(self):
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'trace'
   p.write_bytes(b'TFPT0001'+a.LAYOUT.pack(100,1,64,0,4,0,0,24)+a.LAYOUT.pack(101,1,32,0,4,0,0,25))
   rows=a.decode(p,0)
   self.assertEqual([r['kind']for r in rows],['bulk_end_enter','bulk_tile_ready'])
   self.assertEqual(rows[-1]['bytes'],32)
 def test_overlapping_intervals_not_double_counted(self):
  self.assertEqual(a.merge([(0,10),(5,12),(12,20)]),[(0,20)])
  self.assertEqual(a.intersect([(0,10),(5,20)],[(3,8),(7,15)]),[(3,15)])
  self.assertEqual(a.complement([(3,8),(5,10)],0,15),[(0,3),(10,15)])


class QueueIntervals(unittest.TestCase):
 def test_overlap_excludes_touching_ends_and_merges_shared_spans(self):
  from analyze_pipeline import overlapping
  self.assertEqual(overlapping([(0,10),(10,20)]),([],1))
  self.assertEqual(overlapping([(0,10),(2,6),(4,12)]),([(2,10)],3))

if __name__=='__main__':unittest.main()
