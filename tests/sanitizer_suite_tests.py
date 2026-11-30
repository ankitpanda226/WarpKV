"""CPU fixtures for sanitizer result gates; no actual sanitizer/GPU execution."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import sanitizer_suite as suite

def fixture(case):
    record=dict(case=case,status='passed',roundtrip_checks=4,max_abs_error=0.,
                torch='fixture',cuda='fixture',device='Fixture GPU',**suite.EXPECTED[case])
    return 'SANITIZER_PROBE '+json.dumps(record)+'\n'

def report(tool):
    return '========= COMPUTE-SANITIZER\n========= '+('RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' if tool=='racecheck' else 'ERROR SUMMARY: 0 errors')+'\n'

class SanitizerProtocolTests(unittest.TestCase):
    def test_all_tools_and_cases(self):
        for tool in suite.TOOLS:
            for case in suite.EXPECTED:suite.validate(tool,case,fixture(case),report(tool))

    def test_missing_coverage_and_errors_rejected(self):
        text=fixture('append');good=report('memcheck')
        for stdout,log in (('',good),(text+text,good),(text,''),(text,good+good),
                           (text,good.replace('0 errors','1 errors')),
                           (text,good+'========= ERROR SUMMARY: 2 errors\n')):
            with self.assertRaises(ValueError):suite.validate('memcheck','append',stdout,log)
        record=json.loads(text.split(' ',1)[1])
        for key,value in (('append_calls',0),('decode_calls',0),('case','bridge'),('roundtrip_checks',0),('device',''),('max_abs_error',float('nan'))):
            bad=copy.deepcopy(record);bad[key]=value
            with self.assertRaises(ValueError):suite.validate('memcheck','append','SANITIZER_PROBE '+json.dumps(bad),good)
        with self.assertRaises(ValueError):suite.validate('racecheck','append',text,report('racecheck').replace('0 warnings','1 warnings'))

    def test_failed_worker_and_timeout_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);exe=root/'tool-fixture'
            exe.write_text('#!/bin/sh\necho partial\necho failed >&2\nexit 99\n');exe.chmod(0o755)
            with self.assertRaises(RuntimeError):suite.run_one(exe,sys.executable,'memcheck','bridge',root)
            record=json.loads((root/'memcheck-bridge.json').read_text());self.assertEqual(record['returncode'],99)
            self.assertEqual(record['status'],'failed')
            self.assertEqual((root/'memcheck-bridge.stdout.log').read_text(),'partial\n')
            exe.write_text('#!/usr/bin/env python3\nimport time\nprint("partial",flush=True)\ntime.sleep(2)\n')
            with self.assertRaises(subprocess.TimeoutExpired):suite.run_one(exe,sys.executable,'memcheck','bridge',root,timeout=.2)
            record=json.loads((root/'memcheck-bridge.json').read_text());self.assertEqual(record['status'],'failed')
            self.assertIsNone(record['returncode'])

if __name__=='__main__':unittest.main()
