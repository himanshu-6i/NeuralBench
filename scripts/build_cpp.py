"""Compile the native C++ CPU compute engine into build/neuralbench_cpu.{dll,so}."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "cpp" / "src" / "neuralbench_cpu.cpp"
INC = ROOT / "cpp" / "include"
BUILD_DIR = ROOT / "build"


def build() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    system = platform.system()
    if system == "Windows":
        out = BUILD_DIR / "neuralbench_cpu.dll"
    elif system == "Darwin":
        out = BUILD_DIR / "neuralbench_cpu.dylib"
    else:
        out = BUILD_DIR / "neuralbench_cpu.so"

    gxx = shutil.which("g++")
    if gxx is None:
        # Check common MSYS2 locations on Windows
        for candidate in (
            r"C:\msys64\ucrt64\bin\g++.exe",
            r"C:\msys64\mingw64\bin\g++.exe",
        ):
            if Path(candidate).exists():
                gxx = candidate
                break

    if gxx is None:
        raise RuntimeError(
            "g++ compiler not found. Install MSYS2 g++ (Windows) or build-essential (Linux)."
        )

    cmd = [
        gxx,
        "-O3",
        "-std=c++17",
        "-march=native",
        "-fopenmp",
        "-ffast-math",
        "-shared",
        f"-I{INC}",
        str(SRC),
        "-o",
        str(out),
    ]
    if system != "Windows":
        cmd.append("-fPIC")
    else:
        # Keep runtime clean on Windows while still dynamically linking libgomp if needed
        cmd.extend(["-static-libgcc", "-static-libstdc++"])

    print("Compiling native C++ engine:")
    print("  " + " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("STDOUT:", res.stdout, file=sys.stderr)
        print("STDERR:", res.stderr, file=sys.stderr)
        raise RuntimeError(f"Compilation failed with exit code {res.returncode}")

    print(f"Built {out} ({out.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    build()
