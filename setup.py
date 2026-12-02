#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import glob
import os

# Get the directory containing this setup.py
root_dir = os.path.dirname(os.path.abspath(__file__))

# CUTLASS include path
cutlass_include = os.path.join(root_dir, "external", "cutlass", "include")

# Check if CUTLASS exists
if not os.path.exists(cutlass_include):
    raise RuntimeError(
        f"CUTLASS not found at {cutlass_include}\n"
        "Please ensure the external/cutlass submodule is initialized:\n"
        "  git submodule update --init --recursive"
    )


def cuda_include_dirs():
    """CUDA header directories, covering both toolkit layouts.

    A `/usr/local/cuda-X.Y` toolkit puts headers in `include/`, which is the only
    place torch's extension builder looks. conda-forge's `cuda-cudart-dev` instead
    uses `$PREFIX/targets/<arch>/include`, so building against a toolchain that
    lives in the conda environment -- which is what `environment.yml` now installs,
    so that the toolkit is the one the environment declares rather than whatever
    the host happens to carry -- fails with `cuda_runtime.h: No such file or
    directory`.

    It fails only for the `.cpp` sources: nvcc finds its own headers implicitly,
    and the host compiler does not, so the `.cu` files build and
    `quantize_native_bindings.cpp` is where it stops.
    """
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not home:
        return []
    candidates = [os.path.join(home, "include")]
    candidates += sorted(glob.glob(os.path.join(home, "targets", "*", "include")))
    return [d for d in candidates
            if os.path.exists(os.path.join(d, "cuda_runtime.h"))]


setup(
    name="moiz-mxfp4-train",
    version="0.1.0",
    description="MXFP4 training on NVIDIA Blackwell: native FP4 GEMMs for the forward "
                "and backward passes",
    author="Moiz Yousufi",
    url="https://github.com/moizyousufi/MoizMXFP4-Train",
    license="Apache-2.0",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    ext_modules=[
        CUDAExtension(
            name="mxfp4_llm.backends.blackwell_native",
            sources=[
                "csrc/cuda/blackwell/quantize_native_fp4.cu",
                "csrc/cuda/blackwell/layernorm_quantize_fused.cu",
                "csrc/cuda/blackwell/quantize_native_bindings.cpp",
            ],
            include_dirs=[
                os.path.join(root_dir, "csrc", "common"),
                cutlass_include,
                *cuda_include_dirs(),
            ],
            extra_compile_args={
                "cxx": [
                    "-O3",
                    # Recent PyTorch headers require C++20. The CUDA-only
                    # translation units below do not include those headers.
                    "-std=c++20",
                ],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-std=c++17",
                    # B200 (SM100a), B300 (SM103a) and RTX 5090 (SM120a).
                    # The 'a' suffix enables advanced features like FP4
                    # instructions, and ties the code to that exact compute
                    # capability: an sm_100a kernel does not run on a B300.
                    "-gencode=arch=compute_100a,code=sm_100a",  # B200
                    "-gencode=arch=compute_103a,code=sm_103a",  # B300
                    "-gencode=arch=compute_120a,code=sm_120a",  # RTX 5090
                    # Enable CUTLASS native FP4 instructions
                    "-DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1",
                    "-DCUTLASS_ARCH_MMA_SM100A_ENABLED=1",
                    "-DCUTLASS_ARCH_MMA_SM120A_ENABLED=1",
                    # CRITICAL: Enable native PTX FP4/FP6 conversion instructions
                    "-DCUDA_PTX_FP4FP6_CVT_ENABLED",
                    # Suppress warnings from CUTLASS
                    "-Xcudafe", "--diag_suppress=partial_override",
                    "-Xcudafe", "--diag_suppress=virtual_function_decl_hidden",
                ],
            },
        ),
    ],
    cmdclass={
        "build_ext": BuildExtension.with_options(no_python_abi_suffix=True)
    },
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0",
    ],
    extras_require={
        "test": [
            "pytest>=7.0",
            "pytest-cov",
            "pytest-benchmark",
        ],
    },
)
