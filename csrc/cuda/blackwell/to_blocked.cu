// Copyright (c) 2026 Moiz Yousufi
// SPDX-License-Identifier: Apache-2.0
//
// CUDA kernel for TMEM scale swizzle (to_blocked).
//
// Converts E8M0 scale tensor from row-major [rows, cols] to the interleaved
// TMEM block-scaled layout required by Blackwell's tcgen05.mma.block_scale.
//
// Layout derivation (matches Python reference in blackwell_utils.py):
//   1. Tile input into 128×4 blocks: [n_row_blocks, 128, n_col_blocks, 4]
//   2. Permute to [n_row_blocks, n_col_blocks, 128, 4]
//   3. Within each 128×4 block, apply swizzle:
//      element_in_block = (r_in_block) * 4 + c_in_block
//      i2 = r_in_block % 32            (0..31)
//      i3 = r_in_block / 32            (0..3)
//      i1 = c_in_block                 (0..3)
//      out_within_block = i2 * 16 + i3 * 4 + i1
//
// One CUDA thread per output element (gather pattern):
//   - Writes are sequential (coalesced).
//   - Reads are permuted (scattered, L2-friendly for uint8 at these sizes).

#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__global__ void to_blocked_kernel(
    const uint8_t* __restrict__ input,   // [rows, cols] row-major uint8
    uint8_t* __restrict__ output,        // swizzled flat output
    int rows,
    int cols,
    int n_col_blocks   // = ceil(cols / 4)
) {
    // One thread per output element.
    // output size = n_row_blocks * n_col_blocks * 512
    const int out_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total output elements
    const int n_row_blocks = (rows + 127) / 128;
    const int total_out    = n_row_blocks * n_col_blocks * 512;
    if (out_idx >= total_out) return;

    // Decode output index
    const int block        = out_idx / 512;
    const int within_block = out_idx % 512;

    const int rb = block / n_col_blocks;
    const int cb = block % n_col_blocks;

    // Decode within-block swizzle: within_block = i2 * 16 + i3 * 4 + i1
    const int i2 = within_block / 16;           // r_in_block % 32
    const int i3 = (within_block % 16) / 4;    // r_in_block / 32
    const int i1 = within_block % 4;            // c_in_block

    // Map back to input coordinates
    const int r = rb * 128 + i3 * 32 + i2;
    const int c = cb * 4  + i1;

    // Out-of-bounds → zero (padding)
    output[out_idx] = (r < rows && c < cols) ? input[r * cols + c] : 0u;
}

}  // namespace

extern "C" void launch_to_blocked(
    const void* input,
    void* output,
    int rows,
    int cols,
    cudaStream_t stream
) {
    const int n_row_blocks = (rows + 127) / 128;
    const int n_col_blocks = (cols + 3) / 4;
    const int total_out    = n_row_blocks * n_col_blocks * 512;

    constexpr int BLOCK = 256;
    const int grid = (total_out + BLOCK - 1) / BLOCK;

    to_blocked_kernel<<<grid, BLOCK, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(input),
        reinterpret_cast<uint8_t*>(output),
        rows, cols, n_col_blocks
    );
}
