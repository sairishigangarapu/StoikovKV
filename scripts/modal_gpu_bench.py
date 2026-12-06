"""
Modal Serverless Commercial GPU Runner for StoikovKV (`scripts/modal_gpu_bench.py`).

Runs the full 61-test CUDA/Triton/NVML verification suite, 6/6 mutation gate,
Roofline benchmark, and optional 2x-GPU NVLink NCCL KV transport test on
commercial NVIDIA H100 / A100 / L40S GPUs (~$0.05-$0.15 per run on Modal's
$30/month free tier).

Setup (once):
    pip install modal
    modal setup

Run on a single NVIDIA H100 (default) or A100 / L4:
    modal run scripts/modal_gpu_bench.py
    modal run scripts/modal_gpu_bench.py --gpu A100
    modal run scripts/modal_gpu_bench.py --multi-gpu
"""

from __future__ import annotations

import os
import subprocess
import sys

import modal

app = modal.App("stoikov-kv-commercial-gpu-bench")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl")
    .pip_install(
        "torch>=2.4.0",
        "triton>=3.0.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "pyyaml>=6.0",
        "fastapi>=0.110.0",
        "uvicorn>=0.29.0",
        "pydantic>=2.6.0",
        "pydantic-settings>=2.2.0",
        "httpx>=0.27.0",
        "pytest>=8.0.0",
        "pytest-cov>=5.0.0",
        "hypothesis>=6.100.0",
        "prometheus-client>=0.20.0",
        "nvidia-ml-py>=12.535.0",
    )
)

REPO_URL = "https://github.com/sairishigangarapu/StoikovKV.git"


def _ensure_repo() -> None:
    if not os.path.isdir("/app/.git"):
        subprocess.run(f"git clone --depth 1 {REPO_URL} /app", shell=True, check=True)
    else:
        subprocess.run("git pull --ff-only", shell=True, cwd="/app", check=True)


def _run(cmd: str) -> None:
    print(f"\n$ {cmd}", flush=True)
    env = {**os.environ, "PYTHONPATH": "/app/src:/app"}
    subprocess.run(cmd, shell=True, cwd="/app", env=env, check=True)


@app.function(image=image, gpu="H100", timeout=600)
def run_single_gpu_suite() -> None:
    _ensure_repo()
    _run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    _run(
        "pytest "
        "tests/test_fused_sdpa_and_cuda_graph.py "
        "tests/test_industry_verification.py "
        "tests/test_grafana_prometheus_otel.py "
        "tests/test_distributed_apache_grade.py "
        "tests/test_cluster_hikvp_vllm.py "
        "tests/test_cache_and_speculative.py "
        "tests/test_event_bus.py "
        "tests/test_security_hardening.py -v"
    )
    _run("python3 loops/mutation_test_loop.py")
    _run("python3 loops/perf_tuning_loop.py")


@app.function(image=image, gpu="A100:2", timeout=600)
def run_multi_gpu_nccl_test() -> None:
    _ensure_repo()
    _run("nvidia-smi --query-gpu=index,name,memory.total --format=csv")
    nccl_script = (
        "import os, time, torch, torch.distributed as dist; "
        "from stoikov_kv.kv_transport import NCCLKVTransportAdapter, detect_best_transport_backend; "
        "dist.init_process_group('nccl'); "
        "rank = int(os.environ['LOCAL_RANK']); "
        "torch.cuda.set_device(rank); "
        "adapter = NCCLKVTransportAdapter(); "
        "assert detect_best_transport_backend() == 'nccl'; "
        "shape = (8, 4096, 16); "
        "torch.cuda.synchronize(); t0 = time.perf_counter(); "
        "if rank == 0: "
        "  t = torch.arange(shape[0]*shape[1]*shape[2], dtype=torch.int8, device='cuda').view(*shape); "
        "  nb = adapter.send_tensors(1, {'k_i8': t}); "
        "  torch.cuda.synchronize(); "
        "  print(f'[Rank 0 -> Rank 1] Sent {nb/1e6:.2f} MB compressed KV via GPUDirect NCCL in {(time.perf_counter()-t0)*1e3:.2f} ms'); "
        "else: "
        "  out = adapter.recv_tensors(0, {'k_i8': (shape, torch.int8)}, device='cuda'); "
        "  torch.cuda.synchronize(); "
        "  expected = torch.arange(shape[0]*shape[1]*shape[2], dtype=torch.int8, device='cuda').view(*shape); "
        "  assert torch.equal(out['k_i8'], expected); "
        "  print(f'[Rank 1] Verified bit-exact GPUDirect NCCL KV transfer in {(time.perf_counter()-t0)*1e3:.2f} ms!'); "
        "dist.destroy_process_group()"
    )
    _run(f'torchrun --nproc_per_node=2 -c "{nccl_script}"')


@app.local_entrypoint()
def main(gpu: str = "H100", multi_gpu: bool = False) -> None:
    """
    Examples:
        modal run scripts/modal_gpu_bench.py                 # 1x H100 full suite + roofline
        modal run scripts/modal_gpu_bench.py --gpu A100      # 1x A100 full suite + roofline
        modal run scripts/modal_gpu_bench.py --gpu L4        # 1x L4 full suite + roofline
        modal run scripts/modal_gpu_bench.py --multi-gpu     # 2x A100 NVLink NCCL KV handoff
    """
    if multi_gpu:
        print("Launching 2x A100 GPUDirect NCCL KV transport test on Modal...", file=sys.stderr)
        run_multi_gpu_nccl_test.remote()
    else:
        print(f"Launching StoikovKV full verification + roofline on Modal ({gpu})...", file=sys.stderr)
        fn = run_single_gpu_suite.with_options(gpu=gpu)
        fn.remote()
