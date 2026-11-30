#!/usr/bin/env python3
"""Eight unfiltered sanitizer runs; require probe evidence and clean summaries."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from sanitizer_probe import EXPECTED
TOOLS=('memcheck','initcheck','racecheck','synccheck')

def validate(tool,case,stdout,report):
    records=[line[len('SANITIZER_PROBE '):] for line in stdout.splitlines() if line.startswith('SANITIZER_PROBE ')]
    if len(records)!=1:raise ValueError('missing or duplicate successful probe record')
    probe=json.loads(records[0])
    if probe['case']!=case or probe['status']!='passed':raise ValueError('probe case/status mismatch')
    for key,value in EXPECTED[case].items():
        if probe[key]!=value:raise ValueError('probe coverage mismatch')
    if probe['roundtrip_checks']!=4:raise ValueError('missing roundtrip checks')
    if any(not isinstance(probe.get(k),str) or not probe[k] for k in ('torch','cuda','device')):raise ValueError('missing runtime metadata')
    error=probe['max_abs_error']
    if not math.isfinite(error) or not 0<=error<=2e-5:raise ValueError('invalid reference error')
    # Reject extra nonzero summaries too, rather than accepting one clean line.
    if tool=='racecheck':
        summaries=re.findall(r'RACECHECK SUMMARY: (\d+) hazards displayed \((\d+) errors, (\d+) warnings\)',report)
        if summaries!=[('0','0','0')]:raise ValueError('missing or nonzero racecheck summary')
    else:
        summaries=re.findall(r'ERROR SUMMARY: (\d+) errors',report)
        if summaries!=['0']:raise ValueError('missing or nonzero sanitizer summary')
    if 'COMPUTE-SANITIZER' not in report:raise ValueError('sanitizer banner missing')
    return probe

def run_one(sanitizer,python,tool,case,out,timeout=180):
    label=tool+'-'+case
    report=(out/(label+'.tool.log')).resolve()
    command=[str(sanitizer),'--tool',tool,'--error-exitcode','99','--log-file',str(report),
             str(python),str(Path(__file__).resolve().parents[1]/'tests/sanitizer_probe.py'),'--case',case]
    record=dict(tool=tool,case=case,command=command,status='running',returncode=None)
    def save():(out/(label+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    save()
    try:
        with (out/(label+'.stdout.log')).open('w') as stdout,(out/(label+'.stderr.log')).open('w') as stderr:
            result=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=timeout)
        record['returncode']=result.returncode
        if result.returncode:raise RuntimeError('sanitizer/application failed with exit '+str(result.returncode))
        record['probe']=validate(tool,case,(out/(label+'.stdout.log')).read_text(),report.read_text())
        record['status']='complete';save();return record
    except BaseException as error:
        record.update(status='failed',error=str(error));save();raise

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sanitizer',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    library=Path(os.environ['WARPKV_LIBRARY']);sanitizer=args.sanitizer.resolve()
    manifest=dict(status='running',tools=TOOLS,cases=list(EXPECTED),kernel_filter=None,completed=[],
        library=str(library),library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),sanitizer=str(sanitizer),
        sanitizer_sha256=hashlib.sha256(sanitizer.read_bytes()).hexdigest())
    def save():(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    try:
        for tool in TOOLS:
            for case in EXPECTED:
                run_one(sanitizer,sys.executable,tool,case,out)
                manifest['completed'].append(tool+'-'+case);save();print('Completed',tool,case,flush=True)
        manifest['status']='complete';save()
    except BaseException as error:
        manifest.update(status='failed',error=str(error));save();raise

if __name__=='__main__':main()
