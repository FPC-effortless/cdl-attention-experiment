# A1 Process memory counter correction

After the complete timing campaign, all 84 original memory cases reported the same `ru_maxrss` before and after inference: 549781504 bytes. This did not resolve differences between architectures.

An independent lightweight probe reproduced the cause. A parent that touched a 128 MiB allocation reported 139520 KiB of `ru_maxrss`; a newly exec'd Python child inherited that value, while its own `/proc/self/status` reported VmHWM and VmRSS of only 8420 KiB. A second reviewer independently reproduced the behavior with a 96 MiB allocation. The original rusage values are retained as evidence but disqualified for comparing model RAM.

The correction repeats only the 84 memory cases, with the same trained checkpoints, inputs, source, FP32 settings and operations. Each runs in a new exec. `memory_postexec.py` records `/proc/self/status` VmHWM and VmRSS before model loading, after loading, after full prefill, after one decode and after state persistence. These are OS-reported approximate process measures, not exact model-only allocation or a total-system memory measure. The original raw timing file is hash-checked before and after; no latency experiment is repeated or replaced.

The supplemental tensor-state counts and exact persisted continuation are compared with the original measurements. Original source and protocol files remain frozen. This amendment changes measurement implementation after discovering an instrumentation failure; it does not change the models, correctness tolerance or latency endpoints.

Kernel field definitions: https://www.kernel.org/doc/html/v6.13/filesystems/proc.html

The independent audit found small nonmonotonic differences in the approximate stage counters (50 of84 cases, at most776 KiB between final and largest observed reading). The aggregate therefore takes the maximum VmHWM or VmRSS across all recorded stages, rather than assuming that the final read contains the largest value. Every raw stage and the executed worker's source hash remain unchanged. No extra model run is needed for this derivation. Fine RAM rankings should remain qualified as approximate.
