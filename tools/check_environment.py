"""Print basic local ML environment information.

Run this before installing model dependencies, and again after installing
PyTorch. It helps us decide whether DiffusionPen can run locally.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def run_command(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None

    if completed.returncode != 0:
        return None

    return completed.stdout.strip()


def bytes_to_gib(size_in_bytes: int) -> float:
    return size_in_bytes / (1024**3)


def print_python_and_os() -> None:
    print_section("Python and OS")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {platform.python_version()}")
    print(f"Operating system: {platform.platform()}")
    print(f"Machine architecture: {platform.machine()}")


def print_mac_hardware() -> None:
    print_section("Mac Hardware")

    hardware_info = run_command(["system_profiler", "SPHardwareDataType"])
    if hardware_info is None:
        print("Could not read Mac hardware information.")
        return

    interesting_labels = (
        "Model Name:",
        "Model Identifier:",
        "Chip:",
        "Total Number of Cores:",
        "Memory:",
    )

    for line in hardware_info.splitlines():
        stripped = line.strip()
        if stripped.startswith(interesting_labels):
            print(stripped)


def print_tools() -> None:
    print_section("Developer Tools")

    git_version = run_command(["git", "--version"])
    conda_version = run_command(["conda", "--version"])

    print(f"Git installed: {'yes' if git_version else 'no'}")
    if git_version:
        print(f"Git version: {git_version}")

    print(f"Conda installed: {'yes' if conda_version else 'no'}")
    if conda_version:
        print(f"Conda version: {conda_version}")


def print_disk_space() -> None:
    print_section("Disk Space")

    usage = shutil.disk_usage(".")
    print(f"Project disk total: {bytes_to_gib(usage.total):.1f} GiB")
    print(f"Project disk free: {bytes_to_gib(usage.free):.1f} GiB")


def print_torch_status() -> None:
    print_section("PyTorch / GPU")

    try:
        import torch
    except ImportError:
        print("PyTorch installed: no")
        print("CUDA available: no")
        print("Apple Silicon MPS available: cannot check until PyTorch is installed")
        return

    print("PyTorch installed: yes")
    print(f"PyTorch version: {torch.__version__}")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {'yes' if cuda_available else 'no'}")
    if cuda_available:
        print(f"CUDA GPU name: {torch.cuda.get_device_name(0)}")

    has_mps_backend = hasattr(torch.backends, "mps")
    mps_available = has_mps_backend and torch.backends.mps.is_available()
    print(f"Apple Silicon MPS available: {'yes' if mps_available else 'no'}")


def main() -> None:
    print_python_and_os()
    print_mac_hardware()
    print_tools()
    print_disk_space()
    print_torch_status()


if __name__ == "__main__":
    main()
