"""Torch runner protocol tests use explicit fake workers; no framework/GPU import."""
from pathlib import Path
import csv
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch_benchmark as bench

def fake_result(task,iterations):
    h,kv,t,d=task['shape'];split=1 if t==1 else 4 if t<=32 else 8
    rows=[]
    for position in range(3):
        backend=bench.BACKENDS[(position+task['order']-1)%3];custom=backend!='torch_sdpa_math'
        ms=(bench.BACKENDS.index(backend)+1)*(task['seed']-5000)
        rows.append(dict(backend=backend,splits=split if custom else None,cuda_event_ms=ms,host_wall_ms=ms+.1,max_abs_error=0,
            input_kv_bytes=kv*((t+15)//16)*16*d*8 if custom else kv*t*d*8,
            custom_scratch_bytes=h*split*(d+2)*4 if custom else None))
    return dict(shape=task['shape'],seed=task['seed'],order=task['order'],iterations=iterations,rows=rows,
        sdpa_backend='MATH',tf32_allowed=False,dropout_p=0,is_causal=False,gqa_enabled=h!=kv,selected_policy='tokens-v1',
        transfer_host_wall_ms=1,packing_host_wall_ms=2,fixed_split_max_abs_error=0)

class ProtocolTests(unittest.TestCase):
    def test_backend_and_shape_contracts(self):
        task=dict(shape=[8,2,17,7],seed=5001,order=2);valid=fake_result(task,20)
        self.assertEqual(len(bench.validate_trial(valid,task,20)),3)
        cases=[]
        for key,value in (('tf32_allowed',True),('is_causal',True),('sdpa_backend','FLASH'),('dropout_p',.1),('gqa_enabled',False)):
            bad=copy.deepcopy(valid);bad[key]=value;cases.append(bad)
        bad=copy.deepcopy(valid);bad['rows'][0]['cuda_event_ms']=float('nan');cases.append(bad)
        bad=copy.deepcopy(valid);bad['rows'][0]['input_kv_bytes']=99;cases.append(bad)
        bad=copy.deepcopy(valid);bad['rows']=bad['rows'][:-1];cases.append(bad)
        for value in cases:
            with self.assertRaises(ValueError):bench.validate_trial(value,task,20)

    def test_pipeline_statistics_and_failure_evidence(self):
        for failure in (None,'exit','timeout'):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);lib=root/'fake-not-executable.so';lib.write_bytes(b'unit-test fixture only')
                def worker(command,**kwargs):
                    if failure=='timeout':raise subprocess.TimeoutExpired(command,1,output=b'partial fixture',stderr=b'timeout fixture')
                    seed=int(command[command.index('--seed')+1]);order=int(command[command.index('--order')+1]);shape=list(map(int,command[3:7]))
                    task=dict(shape=shape,seed=seed,order=order)
                    if failure=='exit' and seed==5002:return subprocess.CompletedProcess(command,7,'','fixture failure')
                    return subprocess.CompletedProcess(command,0,json.dumps(fake_result(task,3)),'fixture stderr')
                with patch.dict(os.environ,WARPKV_LIBRARY=str(lib)),patch.object(bench.subprocess,'run',side_effect=worker):
                    if failure:
                        with self.assertRaises(RuntimeError):bench.run_suite(root/'results',iterations=3,shapes=((8,2,17,7),))
                    else:
                        summary=bench.run_suite(root/'results',iterations=3,shapes=((8,2,17,7),))
                        self.assertEqual(len(summary),3)
                        self.assertEqual([r['median_cuda_event_ms'] for r in summary],[10.5,3.5,7.0])
                        self.assertEqual(len(list(csv.DictReader((root/'results/trials.csv').open()))),18)
                        with self.assertRaises(FileExistsError):bench.run_suite(root/'results',iterations=3,shapes=((8,2,17,7),))
                manifest=json.loads((root/'results/manifest.json').read_text())
                self.assertEqual(manifest['status'],'failed' if failure else 'complete')
                if failure:
                    self.assertFalse((root/'results/summary.csv').exists());self.assertTrue(list((root/'results/raw').glob('*.stderr.log')))
                else:self.assertEqual(sorted(t['order'] for t in manifest['tasks']),[1,1,2,2,3,3])

if __name__=='__main__':unittest.main()
