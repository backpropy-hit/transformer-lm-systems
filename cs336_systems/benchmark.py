import argparse
import statistics
import timeit
from contextlib import nullcontext

import torch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW

MODEL_PRESETS = {
    "small":  {"d_model": 768,  "d_ff": 3072,  "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096,  "num_layers": 24, "num_heads": 16},
    "large":  {"d_model": 1280, "d_ff": 5120,  "num_layers": 36, "num_heads": 20},
    "xl":     {"d_model": 1600, "d_ff": 6400,  "num_layers": 48, "num_heads": 25},
    "2.7B":   {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
}


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark BasicsTransformerLM forward/backward pass")
    parser.add_argument("--size", choices=list(MODEL_PRESETS.keys()), default="small")
    parser.add_argument("--vocab_size", type=int, default=10_000)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--rope_theta", type=float, default=10_000.0)
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--measure_steps", type=int, default=10)
    parser.add_argument("--mode", choices=["forward", "forward_backward", "train_step"], default="forward_backward")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = MODEL_PRESETS[args.size]
    device = args.device

    dtype_map = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    amp_dtype = dtype_map[args.precision]
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        if (amp_dtype is not None and device.startswith("cuda"))
        else nullcontext()
    )

    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=cfg["d_model"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        d_ff=cfg["d_ff"],
        rope_theta=args.rope_theta,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=1e-3) if args.mode == "train_step" else None
    n_params = sum(p.numel() for p in model.parameters())

    x = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=device)
    y = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device=device)

    def run_once() -> None:
        if args.mode == "forward":
            with torch.no_grad(), autocast_ctx:
                _ = model(x)
        else:
            model.zero_grad(set_to_none=True)
            with autocast_ctx:
                logits = model(x)
                loss = cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            loss.backward()
            if optimizer is not None:
                optimizer.step()

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    for _ in range(args.warmup_steps):
        run_once()
    sync(device)

    times_ms = []
    for _ in range(args.measure_steps):
        sync(device)
        t0 = timeit.default_timer()
        run_once()
        sync(device)
        times_ms.append((timeit.default_timer() - t0) * 1000.0)

    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if device.startswith("cuda")
        else 0.0
    )

    print(
        f"size={args.size:<6} | params={n_params/1e6:6.1f}M | ctx={args.context_length:<4} "
        f"| bs={args.batch_size:<2} | mode={args.mode:<16} | prec={args.precision:<4} "
        f"| mean={mean_ms:7.2f} ms | std={std_ms:5.2f} ms | peak_mem={peak_mem_mb:7.1f} MB"
    )


if __name__ == "__main__":
    main()
