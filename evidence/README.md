# Selected COOK run evidence

These are byte-for-byte copies of selected artifacts downloaded from completed
COOK runs. `provenance.json` records their original relative paths, source
snapshots, job IDs and SHA-256 digests. They are measurements from the recorded
historical snapshots; the current source may include later changes.

Full raw run trees, GPU binaries, shared software and authentication material
are excluded from Git. The accompanying `docs/RUN_*.md` reports describe the
validation, measurement methods and limitations. CPU CI does not rerun GPU jobs.
Only recorded successful measurements support performance claims. Jobs 3797 and 3826
contain the training and fresh-selector sweeps plus memory checks; no hardware-
counter profiling was performed for these runs.
