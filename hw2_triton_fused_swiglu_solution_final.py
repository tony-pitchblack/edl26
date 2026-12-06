"""Check and benchmark fused SwiGLU on a CUDA GPU."""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.testing import do_bench


SHAPE = (8192, 11008)
BLOCK_SIZE = 1024


def swiglu_eager(a, b):
    return F.silu(a) * b


swiglu_compiled = torch.compile(swiglu_eager)


@triton.jit
def _swiglu_forward(A, B, Y, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    a = tl.load(A + offsets, mask=mask, other=0).to(tl.float32)
    b = tl.load(B + offsets, mask=mask, other=0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-a))
    tl.store(Y + offsets, (a * sigmoid) * b, mask=mask)


def swiglu_fwd(a, b):
    y = torch.empty_like(a)
    n_elements = a.numel()
    if n_elements:
        _swiglu_forward[(triton.cdiv(n_elements, BLOCK_SIZE),)](
            a, b, y, n_elements, BLOCK_SIZE
        )
    return y


@triton.jit
def _swiglu_backward(DY, A, B, DA, DB, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    dy = tl.load(DY + offsets, mask=mask, other=0).to(tl.float32)
    a = tl.load(A + offsets, mask=mask, other=0).to(tl.float32)
    b = tl.load(B + offsets, mask=mask, other=0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + tl.exp(-a))
    silu = a * sigmoid
    silu_derivative = sigmoid * (1.0 + a * (1.0 - sigmoid))
    tl.store(DA + offsets, (dy * b) * silu_derivative, mask=mask)
    tl.store(DB + offsets, dy * silu, mask=mask)


def swiglu_bwd(dy, a, b):
    da, db = torch.empty_like(a), torch.empty_like(b)
    n_elements = a.numel()
    if n_elements:
        _swiglu_backward[(triton.cdiv(n_elements, BLOCK_SIZE),)](
            dy.contiguous(), a, b, da, db, n_elements, BLOCK_SIZE
        )
    return da, db


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return swiglu_fwd(a, b)

    @staticmethod
    def backward(ctx, dy):
        a, b = ctx.saved_tensors
        return swiglu_bwd(dy, a, b)


def swiglu(a, b):
    return SwiGLU.apply(a, b)


def check_correctness():
    dtypes = [torch.float32, torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    for dtype in dtypes:
        for shape in [(1, 1), (3, 1000), (17, 4097), (512, 11008)]:
            a = torch.randn(shape, device="cuda", dtype=dtype) * 5
            a.view(-1)[0], a.view(-1)[-1] = 100.0, -100.0
            b = torch.randn(shape, device="cuda", dtype=dtype)
            expected = swiglu_eager(a.float(), b.float()).to(dtype)
            torch.testing.assert_close(swiglu_fwd(a, b), expected)
    print("forward сходится")

    for dtype in dtypes:
        for shape in [(3, 1000), (17, 4097), (512, 11008)]:
            a = (torch.randn(shape, device="cuda", dtype=dtype) * 5).requires_grad_()
            b = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
            dy = torch.randn(shape, device="cuda", dtype=dtype)
            swiglu(a, b).backward(dy)

            a_ref = a.detach().float().requires_grad_()
            b_ref = b.detach().float().requires_grad_()
            swiglu_eager(a_ref, b_ref).backward(dy.float())
            torch.testing.assert_close(a.grad, a_ref.grad.to(dtype))
            torch.testing.assert_close(b.grad, b_ref.grad.to(dtype))
    print("градиенты сходятся")


def implementations(triton_fn):
    return {
        "eager": swiglu_eager,
        "compiled": swiglu_compiled,
        "triton": triton_fn,
    }


def benchmark_swiglu():
    a, b, dy = (torch.randn(SHAPE, device="cuda", dtype=torch.float16) for _ in range(3))
    copy = torch.empty_like(a)
    copy_ms = do_bench(lambda: copy.copy_(a), return_mode="median")
    print(f"FP16 tensor copy at {SHAPE}: {copy_ms:.4f} ms")

    with torch.no_grad():
        forward = {
            name: do_bench(lambda: fn(a, b), return_mode="median")
            for name, fn in implementations(swiglu_fwd).items()
        }

    a.requires_grad_()
    b.requires_grad_()
    training = {
        name: do_bench(
            lambda: fn(a, b).backward(dy), grad_to_none=[a, b], return_mode="median"
        )
        for name, fn in implementations(swiglu).items()
    }

    print("Implementation    Forward (ms / passes)    Forward + backward (ms / passes)")
    for name in forward:
        fwd_ms, train_ms = forward[name], training[name]
        print(
            f"{name:14} {fwd_ms:11.4f} / {2 * fwd_ms / copy_ms:6.2f}"
            f" {train_ms:23.4f} / {2 * train_ms / copy_ms:6.2f}"
        )

    tensor_mib = a.numel() * a.element_size() / 2**20
    print(
        f"One activation: {tensor_mib:.1f} MiB. Saved for backward: "
        f"{3 * tensor_mib:.1f} MiB eager (a, b, silu(a)), "
        f"{2 * tensor_mib:.1f} MiB Triton (a, b)."
    )
    print("Logical tensor passes, forward / forward + backward: eager 5 / 14, fused 3 / 8.")
    return forward, training


PROFILE_METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
)


def profile_region(name, phase, profiler):
    fn = implementations(swiglu)[name]
    a, b = (
        torch.randn(SHAPE, device="cuda", dtype=torch.float16, requires_grad=True)
        for _ in range(2)
    )
    dy = torch.randn_like(a)
    fn(a, b).backward(dy)
    a.grad = b.grad = None

    if phase == "forward":
        operation = lambda: fn(a, b)
    else:
        y = fn(a, b)
        operation = lambda: y.backward(dy)

    torch.cuda.synchronize()
    if profiler == "kernels":
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            operation()
            torch.cuda.synchronize()
        kernels = [event.name for event in trace.events() if event.device_type.name == "CUDA"]
        print(f"{name} {phase}: {len(kernels)} CUDA kernels")
        for kernel in kernels:
            print(f"  {kernel}")
        return

    cudart = torch.cuda.cudart()
    torch.cuda.check_error(cudart.cudaProfilerStart())
    try:
        operation()
        torch.cuda.synchronize()
    finally:
        torch.cuda.check_error(cudart.cudaProfilerStop())


def report_counters(csv_path, name, phase):
    lines = csv_path.read_text().splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith('"ID",')), None)
    if header is None:
        return False
    rows = [row for row in csv.DictReader(lines[header:]) if (row.get("ID") or "").isdigit()]
    if not rows or any(
        row.get(metric) in (None, "", "n/a")
        for row in rows
        for metric in PROFILE_METRICS
    ):
        return False

    def value(row, metric):
        return float(row[metric].replace(",", ""))

    dram_read, dram_write, dram_util, sm_util = PROFILE_METRICS
    read = sum(value(row, dram_read) for row in rows)
    written = sum(value(row, dram_write) for row in rows)
    print(f"{name} {phase}: {len(rows)} kernels, DRAM read {read:,.0f} B, write {written:,.0f} B")
    logical_read, logical_write = logical_profile_bytes(name, phase)
    print(
        f"  Logical read {logical_read:,} B, write {logical_write:,} B "
        f"(measured difference {100 * (read / logical_read - 1):+.1f}% read, "
        f"{100 * (written / logical_write - 1):+.1f}% write)"
    )
    for row in rows:
        print(
            f"  read {value(row, dram_read):,.0f} B, write {value(row, dram_write):,.0f} B, "
            f"DRAM {value(row, dram_util):.1f}%, SM {value(row, sm_util):.1f}%  {row['Kernel Name']}"
        )
    return True


def logical_profile_bytes(name, phase):
    passes = {
        "eager": {"forward": (3, 2), "backward": (6, 3)},
        "fused": {"forward": (2, 1), "backward": (3, 2)},
    }
    read, write = passes["eager" if name == "eager" else "fused"][phase]
    tensor_bytes = SHAPE[0] * SHAPE[1] * 2
    return read * tensor_bytes, write * tensor_bytes


def profile_swiglu(directory):
    directory.mkdir(parents=True, exist_ok=True)
    ncu = shutil.which("ncu")
    if ncu is None:
        print("Nsight Compute executable unavailable. Collecting kernel names with PyTorch.")
    counters_available = ncu is not None
    for name in implementations(swiglu):
        for phase in ("forward", "backward"):
            worker = [sys.executable, str(Path(__file__).resolve()), "--profile-region", name, phase]
            if counters_available:
                csv_path = directory / f"{name}_{phase}.csv"
                with csv_path.open("w") as output:
                    result = subprocess.run(
                        [
                            ncu, "--profile-from-start", "off", "--page", "raw", "--csv",
                            "--print-units", "base",
                            "--metrics", ",".join(PROFILE_METRICS), *worker, "ncu",
                        ],
                        stdout=output,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if result.returncode == 0 and report_counters(csv_path, name, phase):
                    continue
                for line in csv_path.read_text().splitlines():
                    if line.lstrip().startswith("==ERROR=="):
                        print(line)
                print(f"Nsight Compute counters unavailable. See {csv_path}.")
                counters_available = False
            subprocess.run([*worker, "kernels"], check=True)


class MLP(nn.Module):
    def __init__(self, act, d_model=4096, hidden=11008):
        super().__init__()
        self.act = act
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.down(self.act(self.gate(x), self.up(x)))


def benchmark_mlp():
    tokens, d_model, hidden = 2048, 4096, 11008
    x = torch.randn(tokens, d_model, device="cuda", dtype=torch.float16, requires_grad=True)
    dy = torch.randn_like(x)
    eager = MLP(swiglu_eager).to(device=x.device, dtype=x.dtype)
    fused = MLP(swiglu).to(device=x.device, dtype=x.dtype)
    fused.load_state_dict(eager.state_dict())
    variants = {"eager": eager, "compiled": torch.compile(eager), "triton": fused}

    times = {}
    print(f"FP16 MLP forward + backward, {tokens} tokens")
    for name, model in variants.items():
        parameters = [x, *model.parameters()]
        for parameter in parameters:
            parameter.grad = None
        times[name] = do_bench(
            lambda: model(x).backward(dy), grad_to_none=parameters, return_mode="median"
        )
        print(f"  {name:8} {times[name]:.4f} ms")

    flops = 3 * 3 * 2 * tokens * d_model * hidden
    print(f"MLP GEMMs: {flops / 1e12:.3f} TFLOP; T4 ideal at 65 TFLOP/s: {flops / 65e9:.2f} ms")
    a, b = (
        torch.randn(tokens, hidden, device=x.device, dtype=x.dtype, requires_grad=True)
        for _ in range(2)
    )
    activation_grad = torch.randn_like(a)
    print("Isolated SwiGLU forward + backward at the MLP's activation shape")
    for name, fn in {"eager": swiglu_eager, "triton": swiglu}.items():
        activation_ms = do_bench(
            lambda: fn(a, b).backward(activation_grad),
            grad_to_none=[a, b],
            return_mode="median",
        )
        print(f"  {name:8} {activation_ms:.4f} ms ({100 * activation_ms / times[name]:.1f}% of block time)")
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, help="directory for Nsight Compute CSVs")
    parser.add_argument(
        "--profile-region", nargs=3, metavar=("IMPL", "PHASE", "PROFILER"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.profile_region:
        profile_region(*args.profile_region)
        return

    print(f"CUDA GPUs visible: {torch.cuda.device_count()} ({torch.cuda.get_device_name(0)})")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}")
    torch.manual_seed(0)
    check_correctness()
    forward, training = benchmark_swiglu()
    mlp = benchmark_mlp()
    print(
        f"Eager/Triton speedup: {forward['eager'] / forward['triton']:.2f}x forward, "
        f"{training['eager'] / training['triton']:.2f}x forward + backward, "
        f"{mlp['eager'] / mlp['triton']:.2f}x full MLP."
    )
    if args.profile_dir:
        profile_swiglu(args.profile_dir)


if __name__ == "__main__":
    main()
