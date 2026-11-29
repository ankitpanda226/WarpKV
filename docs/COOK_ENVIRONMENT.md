# COOK environment evidence — November 29, 2026

Source: user supplied Terminal output from `module avail` and
`sinfo -o "%P %a %l %G"`. The assistant did not log into COOK.

Relevant listed modules:

- cuda/11.8.0
- cuda/12.6.3 (default)
- cmake/3.31.10
- ninja/1.13.0
- python/3.10.21
- python/3.13.15
- pytorch-r580/2.13-cu126

Reported partitions: k80, gtx (default), t4, rtx. Each reported a two-hour
maximum. GRES lists GPU resources on nodes; it does not establish that those
GPUs are currently idle or identify their exact models.

The first smoke runs use gtx and CUDA 12.6.3, with a 15-minute limit.
No GCC module was listed; the module-provided/default host compiler must be
checked by the CUDA build. Do not switch to k80 or rtx without checking their
GPU model and toolkit compatibility. CUDA 12.6 native compilation is not a
Blackwell configuration.

No NCCL module appears in the supplied listing. NCCL headers and libraries
may exist elsewhere, but their availability and location are unverified.
CollectiveForge's GPU job must wait for that dependency check.
