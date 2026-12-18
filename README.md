@'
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