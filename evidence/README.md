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
counter profiling was performed for these runs. Job 3837 adds the schema-2
GQA/MQA profile, including all 48 raw process records, CSVs and stderr logs,
plus test and memory-check evidence. Earlier CSV formats remain unchanged.

Job 3872 adds the eager Torch adapter comparison: all 36 raw worker records,
preparation metrics, trial/summary CSVs, environment, tests, compiler and bridge
linkage/hash metadata are included. The shared-library binary itself is excluded.
This uses a distinct framework-comparison schema; older evidence is unchanged.
