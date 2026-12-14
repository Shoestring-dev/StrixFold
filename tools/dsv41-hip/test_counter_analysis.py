"""Reject incomplete groups and keep warmup/decode dispatches out of summaries."""
import unittest
from analyze_counters import METRICS, summarize


class CounterTest(unittest.TestCase):
    def rows(self):
        return [dict(Start_Timestamp=str(start), End_Timestamp=str(start+10),
                     Kernel_Name='kernel', Counter_Name=metric, Counter_Value='25',
                     Grid_Size='256', Dispatch_Id=str(i), Process_Id='100',
                     VGPR_Count='128', LDS_Block_Size='4096', Scratch_Size='0')
                for i, start in enumerate((0, 100, 200)) for metric in METRICS]

    def test_request_and_clock_filter(self):
        out = summarize(self.rows(), 'kernel', 105, 120, lambda t: t+5)
        self.assertEqual(out['dispatches'], 1)
        self.assertEqual(out['metrics']['OccupancyPercent']['mean'], 25)
        self.assertEqual(out['vgpr_lds_scratch'], [('128', '4096', '0')])

    def test_missing_counter_or_wrong_kernel_rejected(self):
        rows = self.rows()
        rows = [r for r in rows if r['Counter_Name'] != 'MemUnitBusy']
        with self.assertRaises(ValueError):
            summarize(rows, 'kernel', 90, 120)
        with self.assertRaises(ValueError):
            summarize(self.rows(), 'wrong', 90, 120)

    def test_invalid_normalization_excludes_the_whole_dispatch(self):
        rows = self.rows()
        for row in rows:
            if row['Dispatch_Id'] == '2' and row['Counter_Name'] == 'OccupancyPercent':
                row['Counter_Value'] = '1400'
        out = summarize(rows, 'kernel', 90, 220)
        self.assertEqual(out['captured_dispatches'], 2)
        self.assertEqual(out['dispatches'], 1)
        self.assertEqual(out['metrics']['MemUnitBusy']['n'], 1)
        self.assertEqual(out['rejected_normalization_dispatches'][0]['dispatch'], '2')

    def test_nonfinite_counter_rejected(self):
        rows = self.rows()
        for row in rows:
            row['Counter_Value'] = 'nan'
        with self.assertRaises(ValueError):
            summarize(rows, 'kernel', 90, 120)


if __name__ == '__main__':
    unittest.main()
