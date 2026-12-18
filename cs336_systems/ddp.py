import torch
import torch.distributed as dist
import torch.nn as nn


class DDPIndividualParameters(nn.Module):
    """DDP wrapper that broadcasts params from rank 0 and overlaps async all-reduce with backward."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        self._handles: list[tuple[dist.Work, torch.nn.Parameter]] = []

        # 1. Broadcast initial parameters (and buffers) from rank 0 so all ranks start identical
        with torch.no_grad():
            for param in self.module.parameters():
                dist.broadcast(param.data, src=0)
            for buf in self.module.buffers():
                dist.broadcast(buf.data, src=0)

        # 2. Register a hook that launches async all-reduce as soon as each param's grad is ready
        for param in self.module.parameters():
            if param.requires_grad:
                param.register_post_accumulate_grad_hook(self._make_hook())

    def _make_hook(self):
        def _hook(param: torch.nn.Parameter) -> None:
            if param.grad is not None:
                # Use SUM + divide after wait() so it works on both Gloo (CPU) and NCCL (GPU)
                handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
                self._handles.append((handle, param))

        return _hook

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_synchronization(self) -> None:
        """Wait for all in-flight all-reduces to finish and average the gradients."""
        world_size = dist.get_world_size()
        for handle, param in self._handles:
            handle.wait()
            param.grad.div_(world_size)
        self._handles.clear()
