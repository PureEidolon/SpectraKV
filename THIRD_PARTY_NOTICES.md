# Third-party code

`kv_src/baselines/adakv.py` is the local Ada-SnapKV adaptation described in
its module header. SpectraKV imports its `AdaKVFlattenedCache` and
`AdaKVLayerMeta` classes for the optional adaptive-head runtime. The default
fixed-head policy does not select blocks using AdaKV.

Upstream: https://github.com/FFY0/AdaKV

The upstream MIT license and notices are preserved verbatim in
[`licenses/AdaKV-LICENSE.txt`](licenses/AdaKV-LICENSE.txt).

PyTorch, Transformers, FlashAttention, Accelerate, and bitsandbytes are
external dependencies and retain their respective licenses. Model weights
and benchmark data are not distributed in this repository.

The additional baseline adapters implement the Full attention, StreamingLLM,
H2O, and SnapKV selection policies. Their original local headers are retained.
The evaluation scripts include local adaptations of the InfiniteBench and
LongBench metrics, including the project's lightweight ROUGE-L scorer.

- InfiniteBench: https://github.com/OpenBMB/InfiniteBench
- LongBench: https://github.com/THUDM/LongBench
- SnapKV: https://github.com/FasterDecoding/SnapKV
- StreamingLLM: https://github.com/mit-han-lab/streaming-llm
- H2O: https://github.com/FMInference/H2O

No new blanket license is assigned to third-party material by this export.
