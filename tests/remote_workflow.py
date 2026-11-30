"""Exercise real rsync/tar with a local SSH/Slurm test double; no network."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

repository = Path(__file__).resolve().parents[1]
project_name = (repository / 'config/project-name').read_text().strip()
with tempfile.TemporaryDirectory(prefix='cook-workflow-') as tmp:
    root = Path(tmp)
    remote = root / 'remote'
    remote.mkdir()
    binaries = root / 'bin'
    binaries.mkdir()
    ssh = binaries / 'ssh'
    ssh.write_text('''#!/usr/bin/env bash
set -euo pipefail
if [ "$1" = -F ]; then shift 2; fi
[ "$1" = cook-gpu ] || exit 2
shift
cd "$MOCK_COOK_HOME"
exec bash -c "$*"
''')
    ssh.chmod(0o755)
    sbatch = binaries / 'sbatch'
    sbatch.write_text('''#!/usr/bin/env bash
set -euo pipefail
test -f "${@: -1}"
printf 'Batch script: %s\\n' "${@: -1}"
test -f kernels/main.cu
printf 'Submitted batch job 12345\\n'
''')
    sbatch.chmod(0o755)
    env = dict(os.environ, PATH=str(binaries) + ':' + os.environ['PATH'],
               MOCK_COOK_HOME=str(remote))
    # Match the renamed source directory used by actual Slurm submissions.
    local = root / 'path with spaces' / '20261129T075043Z-2084787'
    shutil.copytree(repository, local,
                    ignore=shutil.ignore_patterns('.git', 'build*', 'results', 'runs', '__pycache__'))
    script = local / 'scripts/cook.sh'
    def run(*args):
        return subprocess.run(['bash', str(script), *args], env=env,
                              capture_output=True, text=True)
    submitted = run('submit', 'gtx')
    if submitted.returncode:
        raise RuntimeError(submitted.stdout + submitted.stderr)
    project = remote / 'gpu-projects' / project_name
    snapshots = list((project / 'runs').iterdir())
    assert len(snapshots) == 1
    snapshot = snapshots[0]
    assert not (project / '.git').exists()
    assert not (project / 'build-cpu').exists()
    assert not (snapshot / 'runs').exists()
    original = (snapshot / 'kernels/main.cu').read_text()
    (project / 'kernels/main.cu').write_text('modified after submission')
    assert (snapshot / 'kernels/main.cu').read_text() == original
    results = snapshot / 'results/cook-12345'
    results.mkdir(parents=True)
    (results / 'benchmark.csv').write_text('synthetic workflow fixture only')
    fetched = run('fetch')
    if fetched.returncode:
        raise RuntimeError(fetched.stdout + fetched.stderr)
    assert (local / 'results/remote' / snapshot.name / 'results/cook-12345/benchmark.csv').read_text() == 'synthetic workflow fixture only'
    torch_job=run('torch','t4')
    assert torch_job.returncode==0,torch_job.stdout+torch_job.stderr
    assert 'Batch script: torch.sbatch' in torch_job.stdout
    append_job=run('append','t4')
    assert append_job.returncode==0,append_job.stdout+append_job.stderr
    assert 'Batch script: append.sbatch' in append_job.stdout
    assert run('append','bad;partition').returncode==2
    fused_job=run('fused','t4')
    assert fused_job.returncode==0,fused_job.stdout+fused_job.stderr
    assert 'Batch script: fused-append.sbatch' in fused_job.stdout
    assert run('fused','bad;partition').returncode==2
    sanitized=run('sanitize','t4')
    assert sanitized.returncode==0,sanitized.stdout+sanitized.stderr
    assert 'Batch script: sanitizer.sbatch' in sanitized.stdout
    assert run('sanitize','bad;partition').returncode==2
    assert 'Batch script: cook.sbatch' in submitted.stdout
    assert run('torch','bad;partition').returncode==2
    assert run('submit', 'bad;partition').returncode == 2
    extra=run('features','t4')
    assert extra.returncode==0,extra.stdout+extra.stderr
    assert 'features.sbatch' in extra.stdout
    assert run('features','bad;partition').returncode==2
    guard_env = dict(env)
    guard_env.pop('SLURM_JOB_ID', None)
    guard = subprocess.run(['bash', str(local / 'cook.sbatch')], env=guard_env,
                           capture_output=True, text=True)
    assert guard.returncode != 0 and 'Submit via sbatch' in guard.stderr
    torch_guard=subprocess.run(['bash',str(local/'torch.sbatch')],env=guard_env,capture_output=True,text=True)
    assert torch_guard.returncode!=0 and 'Submit via sbatch' in torch_guard.stderr
    append_guard=subprocess.run(['bash',str(local/'append.sbatch')],env=guard_env,capture_output=True,text=True)
    assert append_guard.returncode!=0 and 'Submit via sbatch' in append_guard.stderr
    fused_guard=subprocess.run(['bash',str(local/'fused-append.sbatch')],env=guard_env,capture_output=True,text=True)
    assert fused_guard.returncode!=0 and 'Submit via sbatch' in fused_guard.stderr
    sanitizer_guard=subprocess.run(['bash',str(local/'sanitizer.sbatch')],env=guard_env,capture_output=True,text=True)
    assert sanitizer_guard.returncode!=0 and 'Submit via sbatch' in sanitizer_guard.stderr
    extra_guard=subprocess.run(['bash',str(local/'features.sbatch')],env=guard_env,capture_output=True,text=True)
    assert extra_guard.returncode!=0 and 'Submit via sbatch' in extra_guard.stderr
print('COOK sync/snapshot/submit/fetch, path quoting, partition validation and allocation guard passed')
