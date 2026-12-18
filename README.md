# transformer-lm-systems

Systems-level optimizations for Transformer language models, covering end-to-end GPU benchmarking, FlashAttention-2 (PyTorch and Triton), Distributed Data Parallel (DDP), optimizer state sharding, and Fully Sharded Data Parallel (FSDP).

## Implemented Modules

| File | Description |
|---|---|
| `cs336_systems/benchmark.py` | End-to-end `BasicsTransformerLM` benchmarking across model presets (`small`–`2.7B`), precisions (`fp32`/`bf16`/`fp16`), warmup steps, CUDA synchronization, and peak memory tracking. |
| `cs336_systems/flash_attention.py` | Pure PyTorch FlashAttention-2 reference (`torch.autograd.Function`) with tiled online softmax, causal early-exit, and log-sum-exp recomputation in backward. |
| `cs336_systems/flash_attention_triton.py` | Triton FlashAttention-2 forward kernel (`@triton.jit`) using block pointers, SRAM tiling, `float32` accumulators, and causal masking, paired with an autograd wrapper. |
| `cs336_systems/ddp.py` | `DDPIndividualParameters` wrapper with rank-0 parameter/buffer broadcast, post-accumulate gradient hooks for async `all_reduce` overlap, and `SUM` + divide averaging for Gloo/NCCL compatibility. |
| `cs336_systems/sharded_optimizer.py` | `ShardedOptimizer` wrapper that shards optimizer state round-robin across ranks and broadcasts updated parameters after each step. |
| `cs336_systems/fsdp.py` | `FSDP` wrapper that shards `Linear`/`Embedding` weights, replicates remaining parameters (e.g., `RMSNorm`), performs `all_gather` in forward/backward hooks and `reduce_scatter` in gradient hooks, and supports `fp32` and `fp16` mixed precision. |

## Setup

```bash
git clone [https://github.com/backpropy-hit/transformer-lm-systems.git](https://github.com/backpropy-hit/transformer-lm-systems.git)
cd transformer-lm-systems
pip install -q einx einops jaxtyping pytest pytest-timeout
pip install -q -e ./cs336-basics --no-deps
```

## Benchmarks (Google Colab GPU)

End-to-end `forward_backward` pass (`batch_size=4`, synthetic tokens):

| Size | Params | Context | Precision | Mean (ms) | Std (ms) | Peak VRAM (MB) |
|---|---:|---:|---|---:|---:|---:|
| `small` | 128.6M | 256 | `fp32` | 256.50 | 1.66 | 2048.0 |
| `small` | 128.6M | 256 | `fp16` | 114.75 | 11.15 | 1830.6 |
| `small` | 128.6M | 512 | `fp16` | 247.70 | 0.98 | 3319.2 |
| `medium` | 423.2M | 256 | `fp16` | 300.91 | 1.39 | 4949.1 |

### Key Takeaways
* Switching `small` (`ctx=256`) from `fp32` to `fp16` speeds up the step by **2.24×** (256.50 ms → 114.75 ms) and lowers peak VRAM by **217.4 MB**.
* Doubling context length (`small`, `ctx=256` → `512`, `fp16`) increases runtime by **2.16×** and peak VRAM by **1.81×** (1830.6 MB → 3319.2 MB).
* Scaling from `small` (128.6M) to `medium` (423.2M) is **3.29×** more parameters, **2.70×** peak VRAM, and **2.62×** step time.

### Reproduce Benchmarks in Colab

```bash
!git clone [https://github.com/backpropy-hit/transformer-lm-systems.git](https://github.com/backpropy-hit/transformer-lm-systems.git)
%cd transformer-lm-systems
!pip install -q einx einops jaxtyping pytest pytest-timeout
!pip install -q -e ./cs336-basics --no-deps

!python -m cs336_systems.benchmark --size small  --context_length 256 --batch_size 4 --precision fp32
!python -m cs336_systems.benchmark --size small  --context_length 256 --batch_size 4 --precision fp16
!python -m cs336_systems.benchmark --size small  --context_length 512 --batch_size 4 --precision fp16
!python -m cs336_systems.benchmark --size medium --context_length 256 --batch_size 4 --precision fp16
```

## Test Results

Full suite verified in a single run: **14 passed in 67.22s (0:01:07)**

| Test Suite | Coverage | Result |
|---|---|---|
| `tests/test_attention.py` | PyTorch & Triton FlashAttention-2 (forward/backward, causal/non-causal) | **6 passed** |
| `tests/test_ddp.py` | `ToyModel`, `ToyModelWithTiedWeights` | **2 passed** |
| `tests/test_sharded_optimizer.py` | `ToyModel`, `ToyModelWithTiedWeights` | **2 passed** |
| `tests/test_fsdp.py` | Correctness & gradient sync (`fp32`, `fp16`) | **4 passed** |

### Run Tests

```bash
pytest tests/test_attention.py tests/test_ddp.py tests/test_sharded_optimizer.py tests/test_fsdp.py -v
```