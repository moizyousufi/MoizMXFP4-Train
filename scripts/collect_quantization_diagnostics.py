#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""Collect dual-quantizer PTX/resources/SASS and targeted Nsight Compute reports.

Default target is B200. --code-only needs nvcc and cuobjdump but no GPU. Full
collection also needs Nsight Compute (NCU override). All tools
must support the selected Blackwell architecture. Failed stages remain in the
archive and produce a nonzero exit status. No counters are inferred from PTX.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "csrc/cuda/blackwell/quantize_dual_output.cu"


def summarize_ptx(text):
    """Static instruction counts only: not executed-instruction or stall counts."""
    entries = list(re.finditer(r"\.entry\s+([^\s(]+)", text))
    result = []
    for i, match in enumerate(entries):
        body = text[match.end():entries[i + 1].start() if i + 1 < len(entries) else len(text)]
        instructions = Counter()
        for line in body.splitlines():
            line = line.strip()
            instruction = re.match(r"(?:@!?%\w+\s+)?([a-z][\w]*(?:\.[\w]+)*)(?:\s|;)", line)
            if instruction:
                instructions[instruction[1]] += 1
        result.append(dict(symbol=match[1], static_instructions=dict(sorted(instructions.items()))))
    return result


def summarize_resources(resources, sass):
    """Summarize ptxas resources and *static* local-memory instructions by variant."""
    functions = re.split(r"ptxas info\s+: Compiling entry function '([^']+)'", resources)
    sass_functions = re.split(r"\bFunction : ([^\s]+)", sass)
    static_local = {}
    for i in range(1, len(sass_functions), 2):
        body = sass_functions[i + 1]
        static_local[sass_functions[i]] = {
            "static_ldl": len(re.findall(r"\bLDL(?:\.\w+)*\s", body)),
            "static_stl": len(re.findall(r"\bSTL(?:\.\w+)*\s", body)),
        }
    rows = []
    for i in range(1, len(functions), 2):
        symbol, body = functions[i:i + 2]
        variants = re.search(r"quantize_dual_output_v3I"
                             r"Lb([01])ELb([01])ELb([01])ELi([12])E"
                             r"Lb([01])ELb([01])ELb([01])E(?:Lb([01])E)?", symbol)
        if not variants:
            continue
        stack = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, "
                          r"(\d+) bytes spill loads", body)
        used = re.search(r"Used (\d+) registers, used \d+ barriers, "
                         r"(?:\d+ bytes cumulative stack size, )?(\d+) bytes smem", body)
        if not (stack and used):
            raise ValueError(f"ptxas resource format changed for {symbol}")
        sa, sb, rht, tile, gelu, gelu_bwd, bits = map(int, variants.groups()[:7])
        streaming = variants.group(8) == "1"
        rows.append(dict(stoch_A=bool(sa), stoch_B=bool(sb), rht=bool(rht),
                         tn_mult=tile, gelu=bool(gelu), gelu_bwd=bool(gelu_bwd),
                         bit_scale=bool(bits), stream_loads=streaming,
                         registers=int(used[1]),
                         shared_bytes=int(used[2]), stack_bytes=int(stack[1]),
                         spill_stores_bytes=int(stack[2]), spill_loads_bytes=int(stack[3]),
                         **static_local.get(symbol, {})))
    return rows


def discover_tool(name, override, nvcc=None):
    if os.environ.get(override):
        return os.environ[override]
    found = shutil.which(name)
    if found:
        return found
    candidates = []
    if nvcc:
        candidates.append(Path(nvcc).resolve().parent / name)
    candidates.extend([Path("/usr/local/cuda/bin") / name,
                       Path("/usr/local/cuda-13.1/bin") / name])
    if name == "ncu":
        candidates.extend(sorted(Path("/opt/nvidia/nsight-compute").glob("*/ncu"),
                                 reverse=True))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arch", choices=("100a", "120a"), default="100a")
    parser.add_argument("--code-only", action="store_true")
    parser.add_argument("--cold-cache", action="store_true",
                        help="also collect cache-flushed reports; default uses warmed buffers")
    parser.add_argument("--compare-tile", action="store_true",
                        help="also profile stochastic and GELU backward with the 64x64 tile")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or Path(str(out) + ".tar.gz").exists():
        parser.error("choose a fresh output directory and archive name")
    out.mkdir(parents=True)
    env = dict(os.environ, MXFP4_CUDA_LINEINFO="1", MXFP4_DUAL_BIT_SCALE="0")
    env.pop("MXFP4_DUAL_TN_MULT", None)
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    statuses = []

    def run(name, command, *, overrides=None):
        print(f"{name} ...", flush=True)
        started = time.monotonic()
        with (out / f"{name}.log").open("w") as log:
            try:
                proc = subprocess.run(command, env={**env, **(overrides or {})}, cwd=ROOT, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=900)
                code = proc.returncode
            except (OSError, subprocess.TimeoutExpired) as exc:
                log.write(str(exc) + "\n")
                code = 1
        statuses.append(dict(stage=name, command=[str(x) for x in command],
                             overrides=overrides or {}, returncode=code,
                             seconds=time.monotonic() - started))
        return code == 0

    nvcc = discover_tool("nvcc", "NVCC")
    cuobjdump = discover_tool("cuobjdump", "CUOBJDUMP", nvcc)
    ncu = discover_tool("ncu", "NCU", nvcc)
    run("nvcc_version", [nvcc, "--version"])
    if not args.code_only:
        run("gpu", ["nvidia-smi"])
    run("revision", ["git", "rev-parse", "HEAD"])
    run("working_tree", ["git", "status", "--short"])
    # Match production optimization flags; lineinfo adds source correlation.
    flags = [nvcc, "-O3", "--use_fast_math", "--expt-relaxed-constexpr", "-std=c++17",
             "-lineinfo", "-gencode", f"arch=compute_{args.arch},code=sm_{args.arch}",
             f"-DMXFP4_SM_ARCH={1000 if args.arch == '100a' else 1200}", "-DHAS_CUTLASS=1"]
    cubin = out / "dual.cubin"
    ptx = out / "dual.ptx"
    run("resources", flags + ["--cubin", "-Xptxas=-v", str(SOURCE), "-o", str(cubin)])
    if run("ptx_build", flags + ["--ptx", str(SOURCE), "-o", str(ptx)]):
        summary = summarize_ptx(ptx.read_text())
        (out / "ptx_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sass_ok = False
    if cubin.exists():
        sass_ok = run("sass", [cuobjdump, "--dump-sass", str(cubin)])
        run("cubin_resources", [cuobjdump, "--dump-resource-usage", str(cubin)])
    if sass_ok and (out / "resources.log").exists():
        rows = summarize_resources((out / "resources.log").read_text(),
                                   (out / "sass.log").read_text())
        if rows:
            (out / "kernel_resources.json").write_text(json.dumps(rows, indent=2) + "\n")
    for rel in ("csrc/cuda/blackwell/quantize_dual_output.cu", "csrc/common/mxfp4_format.h",
                "csrc/cuda/blackwell/quantize_native_fp4.h", "python/mxfp4_llm/backends/blackwell.py"):
        dest = out / "sources" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    if not args.code_only:
        run("ncu_version", [ncu, "--version"])
        run("ncu_sections", [ncu, "--list-sections"])
        # Confirm GPU/arch match before profiling; offline code-only can target either arch.
        expected = 10 if args.arch == "100a" else 12
        ready = run("gpu_check", [sys.executable, "-c",
                    f"import torch; assert torch.cuda.get_device_capability()[0] == {expected}, "
                    "'GPU does not match --arch'"])
        if ready:
            # Profile replay times are not throughput. Take fresh-process tile
            # timings before starting NCU; ABBA limits simple order drift.
            micro = ROOT / "scripts/bench_dual_quantization.py"
            for label, tile in (("micro_tile2", "2"), ("micro_tile1", "1"),
                                ("micro_tile1_repeat", "1"), ("micro_tile2_repeat", "2")):
                run(label, [sys.executable, str(micro), "--output", str(out / f"{label}.json")],
                    overrides={"MXFP4_DUAL_TN_MULT": tile})
        driver = ROOT / "scripts/profile_dual_quantization.py"
        sections = ["SpeedOfLight", "LaunchStats", "Occupancy", "MemoryWorkloadAnalysis",
                    "SchedulerStats", "WarpStateStats", "InstructionStats", "SourceCounters"]
        counter_failure = False
        configurations = [("nearest", 2048, None), ("stochastic", 2048, None),
                          ("gelu", 8192, None), ("gelu_bwd", 8192, None),
                          ("stochastic", 50304, None)]
        if args.compare_tile:
            configurations += [("stochastic", 2048, "1"), ("gelu_bwd", 8192, "1")]
        for mode, cols, tile in configurations if ready else ():
            for cache in (["none", "all"] if args.cold_cache else ["none"]):
                if counter_failure:
                    break
                name = f"{mode}_{cols}{'_tile1' if tile else ''}_{cache}"
                cmd = [ncu, "--profile-from-start", "off", "--replay-mode", "kernel",
                       "--cache-control", cache, "--clock-control", "none",
                       "--kernel-name", "regex:quantize_dual_output_v3", "--launch-count", "1",
                       "--import-source", "yes", "--source-folders", str(ROOT / "csrc"),
                       "--export", str(out / name)]
                for section in sections:
                    cmd += ["--section", section]
                cmd += [sys.executable, str(driver), "--capture", "--mode", mode,
                        "--cols", str(cols), "--output", str(out / f"{name}.json")]
                succeeded = run(name, cmd, overrides={"MXFP4_DUAL_TN_MULT": tile} if tile else None)
                report = out / f"{name}.ncu-rep"
                if not succeeded or not report.exists() or report.stat().st_size == 0:
                    # Nsight may return success after ERR_NVGPUCTRPERM while writing
                    # no report. Do not waste rented time retrying four more modes.
                    if succeeded:
                        statuses.append(dict(stage=name + "_report", returncode=1,
                                             error="ncu produced no report; check " + name + ".log"))
                    counter_failure = True
                    break
                run(name + "_csv", [ncu, "--import", str(report), "--page", "raw", "--csv"])
                run(name + "_source", [ncu, "--import", str(report), "--page", "source",
                                         "--print-source", "cuda,sass", "--csv"])
        # Save resource usage of the actual JIT extension too, not just the standalone build.
        metadata = next(out.glob("nearest_2048_none.json"), None)
        if metadata:
            binary = json.loads(metadata.read_text())["extension"]
            run("loaded_resources", [cuobjdump, "--dump-resource-usage", binary])
    manifest = dict(arch=args.arch, code_only=args.code_only, cold_cache=args.cold_cache,
                    compare_tile=args.compare_tile,
                    source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), stages=statuses,
                    note="Counter replay times are not throughput measurements. Static PTX counts "
                         "are not dynamic counts. Standalone code uses production optimization flags "
                         "plus lineinfo; runtime metadata identifies the loaded JIT binary.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    archive = Path(str(out) + ".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(out, arcname=out.name)
    print(f"Send archive: {archive}", flush=True)
    return int(any(stage["returncode"] for stage in statuses))


if __name__ == "__main__":
    sys.exit(main())
