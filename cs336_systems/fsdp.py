import math
import torch
import torch.distributed as dist
import torch.nn as nn


class FSDP(nn.Module):
    """Minimal FSDP wrapper that shards Linear/Embedding weights and replicates all other params."""

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        from cs336_basics.model import Embedding, Linear

        self.module = module
        self.compute_dtype = compute_dtype
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        # Track metadata for sharded params (keyed by module id) and replicated params
        self._sharded_meta: dict[int, dict] = {}
        self._replicated_params: list[nn.Parameter] = []

        # 1. Broadcast initial full params and buffers from rank 0 so all ranks start identical
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param.data, src=0)
            for buf in self.module.buffers():
                dist.broadcast(buf.data, src=0)

        # 2. Identify sharded modules (Linear & Embedding) and shard their weights
        sharded_param_ids: set[int] = set()
        for mod in self.module.modules():
            if not isinstance(mod, (Linear, Embedding)):
                continue

            weight = mod.weight
            sharded_param_ids.add(id(weight))
            orig_shape = weight.data.shape
            numel = weight.data.numel()
            shard_size = math.ceil(numel / self.world_size)
            padded_numel = shard_size * self.world_size

            flat = weight.data.contiguous().view(-1)
            if flat.numel() < padded_numel:
                flat = torch.cat([flat, torch.zeros(padded_numel - flat.numel(), dtype=flat.dtype, device=flat.device)])

            start = self.rank * shard_size
            shard = flat[start : start + shard_size].clone()

            # Replace parameter data with this rank's fp32 master shard
            weight.data = shard
            self._sharded_meta[id(mod)] = {
                "orig_shape": orig_shape,
                "numel": numel,
                "shard_size": shard_size,
                "padded_numel": padded_numel,
                "master_dtype": shard.dtype,
                "shard_data": shard,
            }

            # Register forward/backward hooks
            mod.register_forward_pre_hook(self._make_fwd_pre_hook())
            mod.register_forward_hook(self._make_fwd_post_hook())
            if isinstance(mod, Linear):
                mod.register_full_backward_pre_hook(self._make_bwd_pre_hook())
            weight.register_post_accumulate_grad_hook(self._make_grad_hook(mod))

        # 3. Record replicated (non-sharded) parameters
        for param in self.module.parameters():
            if id(param) not in sharded_param_ids and param.requires_grad:
                self._replicated_params.append(param)

    def _all_gather_full_weight(self, mod: nn.Module) -> torch.Tensor:
        meta = self._sharded_meta[id(mod)]
        shard = meta["shard_data"]
        comm_dtype = self.compute_dtype if self.compute_dtype is not None else meta["master_dtype"]
        send_shard = shard.to(comm_dtype)

        gathered = [torch.empty_like(send_shard) for _ in range(self.world_size)]
        dist.all_gather(gathered, send_shard)
        full_flat = torch.cat(gathered, dim=0)[: meta["numel"]]
        return full_flat.view(meta["orig_shape"])

    def _make_fwd_pre_hook(self):
        def hook(mod: nn.Module, inp):
            meta = self._sharded_meta[id(mod)]
            meta["shard_data"] = mod.weight.data
            mod.weight.data = self._all_gather_full_weight(mod)

        return hook

    def _make_fwd_post_hook(self):
        def hook(mod: nn.Module, inp, out):
            meta = self._sharded_meta[id(mod)]
            mod.weight.data = meta["shard_data"]
            mod.weight.grad = None

        return hook

    def _make_bwd_pre_hook(self):
        def hook(mod: nn.Module, grad_output):
            meta = self._sharded_meta[id(mod)]
            meta["shard_data"] = mod.weight.data
            mod.weight.data = self._all_gather_full_weight(mod)
            mod.weight.grad = None

        return hook

    def _make_grad_hook(self, mod: nn.Module):
        def hook(param: nn.Parameter):
            meta = self._sharded_meta[id(mod)]
            full_grad = param.grad

            # Restore fp32 master shard
            param.data = meta["shard_data"]

            if full_grad is None:
                return

            # Pad flattened full gradient and reduce-scatter SUM across ranks
            flat_grad = full_grad.contiguous().view(-1)
            if flat_grad.numel() < meta["padded_numel"]:
                pad = torch.zeros(
                    meta["padded_numel"] - flat_grad.numel(),
                    dtype=flat_grad.dtype,
                    device=flat_grad.device,
                )
                flat_grad = torch.cat([flat_grad, pad])

            chunks = list(flat_grad.chunk(self.world_size, dim=0))
            grad_shard = torch.empty_like(chunks[0])
            dist.reduce_scatter(grad_shard, chunks, op=dist.ReduceOp.SUM)
            param.grad = grad_shard.to(meta["master_dtype"]).div_(self.world_size)

        return hook

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """All-reduce gradients for replicated parameters."""
        for param in self._replicated_params:
            if param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                param.grad.div_(self.world_size)

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, torch.Tensor]:
        """Reconstruct a state dict mapping parameter names to full (unsharded) tensors."""
        full_params: dict[str, torch.Tensor] = {}
        sharded_by_param_id: dict[int, nn.Module] = {id(mod.weight): mod for mod in self.module.modules() if id(mod) in self._sharded_meta}

        for name, param in self.module.named_parameters():
            if id(param) in sharded_by_param_id:
                mod = sharded_by_param_id[id(param)]
                meta = self._sharded_meta[id(mod)]
                shard = param.data
                gathered = [torch.empty_like(shard) for _ in range(self.world_size)]
                dist.all_gather(gathered, shard)
                full_flat = torch.cat(gathered, dim=0)[: meta["numel"]]
                full_params[name] = full_flat.view(meta["orig_shape"]).clone()
            else:
                full_params[name] = param.data.clone()

        return full_params
