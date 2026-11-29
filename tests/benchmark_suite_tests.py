"""Benchmark scheduling, evidence and aggregation tests; no CUDA required."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import benchmark_suite as suite

class SuiteTests(unittest.TestCase):
    def test_fresh_shapes(self):
        self.assertEqual(len(suite.HELDOUT_SHAPES),16)
        self.assertEqual(len(set(suite.HELDOUT_SHAPES)),16)
        self.assertFalse(set(suite.SHAPES)&set(suite.HELDOUT_SHAPES))
        for shape in suite.HELDOUT_SHAPES:
            self.assertTrue(all(1<=n<=limit for n,limit in zip(shape,(32,8192,256))))
    def executable(self,root,fail=False,hang=False):
        p=root/'fake-warpkv'
        p.write_text('''#!/usr/bin/env python3
import sys,time
h,t,d=map(int,sys.argv[1:4]);seed=int(sys.argv[sys.argv.index('--seed')+1]);order=int(sys.argv[sys.argv.index('--order')+1])
'''+("if seed==3002: print('fixture failure',file=sys.stderr);sys.exit(7)\n" if fail else '')+('time.sleep(2)\n' if hang else '')+'''
print('kernel,heads,tokens,dim,splits,ms,max_abs_error,scratch_bytes')
for position in range(4):
    s=(1,2,4,8)[(position+order-1)%4]
    print('paged_decode,%d,%d,%d,%d,%g,0.000001,%d'%(h,t,d,s,(seed-3000)/s,h*s*(d+2)*4))
''');p.chmod(0o755);return p

    def test_schedule_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'results';exe=self.executable(root)
            summary=suite.run_suite(exe,output,shapes=((1,1,1),(3,17,7)),iterations=9)
            manifest=json.loads((output/'manifest.json').read_text())
            self.assertEqual(manifest['status'],'complete');self.assertEqual(manifest['completed_trials'],8)
            self.assertEqual(len(summary),8)
            rows=list(csv.DictReader((output/'trials.csv').open()));self.assertEqual(len(rows),32)
            for shape in ((1,1,1),(3,17,7)):
                tasks=[t for t in manifest['tasks'] if t['shape']==list(shape)]
                self.assertEqual(sorted(t['order'] for t in tasks),[1,2,3,4])
            for r in summary:
                self.assertEqual(r['median_ms'],2.5/r['splits'])
                self.assertEqual(r['p25_ms'],1.75/r['splits'])
                self.assertEqual(r['speedup_over_split1'],r['splits'])
                self.assertEqual(r['best_measured_splits'],8)
            with self.assertRaises(FileExistsError):suite.run_suite(exe,output,shapes=((1,1,1),))

    def test_failed_process_and_timeout_preserve_evidence(self):
        for failure,hang in ((True,False),(False,True)):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);output=root/'results'
                with self.assertRaises(RuntimeError):suite.run_suite(self.executable(root,failure,hang),output,shapes=((1,1,1),),timeout=.1 if hang else 5)
                manifest=json.loads((output/'manifest.json').read_text())
                self.assertEqual(manifest['status'],'failed');self.assertFalse((output/'summary.csv').exists())
                self.assertTrue(list((output/'raw').glob('*.json')))
                self.assertIn('timed out' if hang else 'exit 7',manifest['error'])

    def test_bad_results(self):
        valid=','.join(suite.HEADER)+'\n'+''.join('paged_decode,1,17,7,%d,1,0,%d\n'%(s,s*9*4) for s in suite.SPLITS)
        self.assertEqual(len(suite.parse_output(valid,(1,17,7))),4)
        bad=[valid.replace(',1,0,',',nan,0,'),valid.replace(',1,0,',',0,0,'),valid.replace(',1,17,7,',',1,18,7,'),
             valid.replace(',36\n',',99\n'),valid.replace('paged_decode','wrong'),valid.replace(',8,1,',',4,1,')]
        for value in bad:
            with self.assertRaises(ValueError):suite.parse_output(value,(1,17,7))
        with self.assertRaises(ValueError):suite.run_suite('missing','unused',trials=3)

if __name__=='__main__':unittest.main()
