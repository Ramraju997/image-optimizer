"""Hardware detection: GPU name and VRAM, without requiring torch.

Order of preference: torch.cuda (if installed) -> nvidia-smi -> CPU only.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass

import psutil


@dataclass
class HardwareInfo:
    device: str  # "cuda" or "cpu"
    gpu_name: str | None
    vram_total_mb: int
    vram_free_mb: int
    ram_total_mb: int
    ram_free_mb: int
    torch_available: bool
    cuda_version: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _torch_cuda() -> tuple[str, int, int, str | None] | None:
    try:
        import torch  # noqa: PLC0415
    except Exception:
        return None
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(0)
    return (
        torch.cuda.get_device_name(0),
        total // 2**20,
        free // 2**20,
        torch.version.cuda,
    )


def _nvidia_smi() -> tuple[str, int, int, str | None] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip().splitlines()
    except Exception:
        return None
    if not out:
        return None
    name, total, free = (p.strip() for p in out[0].split(","))
    return name, int(float(total)), int(float(free)), None


def torch_available() -> bool:
    try:
        import importlib.util  # noqa: PLC0415

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def detect(prefer: str = "auto") -> HardwareInfo:
    vm = psutil.virtual_memory()
    gpu = None if prefer == "cpu" else (_torch_cuda() or _nvidia_smi())
    if gpu:
        name, total, free, cuda = gpu
        return HardwareInfo("cuda", name, total, free, vm.total // 2**20,
                            vm.available // 2**20, torch_available(), cuda)
    return HardwareInfo("cpu", None, 0, 0, vm.total // 2**20, vm.available // 2**20,
                        torch_available())


def free_vram_mb() -> int | None:
    gpu = _torch_cuda() or _nvidia_smi()
    return gpu[2] if gpu else None


def empty_cuda_cache() -> None:
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
