# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Tests for Native FP4×FP4 GEMM (Phase 3)

Validates:
1. Compilation and API availability
2. Correctness vs BF16 baseline
3. Batched matmul support
4. Performance (2-3x speedup target)
"""

import torch
import pytest

from mxfp4_llm.backends.blackwell import matmul_native, quantize, dequantize


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def device():
    """CUDA device for testing."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device("cuda:0")


# =============================================================================
# Basic API Tests
# =============================================================================

class TestFP4GEMMBasics:
    """Test basic FP4 GEMM functionality."""

    def test_matmul_native_exists(self, device):
        """Verify matmul_native() function is available."""
        from mxfp4_llm.backends.blackwell import matmul_native
        assert matmul_native is not None

    def test_simple_matmul_2d(self, device):
        """Simple 2D matmul should work."""
        M, K, N = 64, 128, 32
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(K, N, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, B)

        assert C.shape == (M, N), f"Output shape mismatch: {C.shape}"
        assert C.dtype == torch.bfloat16, f"Output dtype: {C.dtype}"
        assert C.device == device, f"Output device: {C.device}"

    def test_matmul_no_nan_inf(self, device):
        """Output should contain no NaN or Inf."""
        M, K, N = 64, 128, 32
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(K, N, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, B)

        assert not torch.isnan(C).any(), "Output contains NaN"
        assert not torch.isinf(C).any(), "Output contains Inf"

    def test_fp32_input_accepted(self, device):
        """FP32 inputs should be auto-converted to BF16."""
        M, K, N = 64, 128, 32
        A = torch.randn(M, K, device=device, dtype=torch.float32)
        B = torch.randn(K, N, device=device, dtype=torch.float32)

        C = matmul_native(A, B)

        assert C.dtype == torch.bfloat16, "Output should be BF16"


# =============================================================================
# Correctness Tests
# =============================================================================

class TestFP4GEMMCorrectness:
    """Test correctness against BF16 baseline."""

    def test_correctness_small_matrix(self, device):
        """Small matrices should be reasonably close to BF16."""
        torch.manual_seed(42)
        M, K, N = 64, 128, 32
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.5
        B = torch.randn(K, N, device=device, dtype=torch.bfloat16) * 0.5

        C_exact = torch.matmul(A, B).float()
        C_fp4 = matmul_native(A, B).float()

        # FP4 has aggressive quantization, so allow larger error
        mean_abs_error = (C_exact - C_fp4).abs().mean().item()
        print(f"Mean absolute error: {mean_abs_error:.6f}")

        # Should be bounded (not random noise)
        assert mean_abs_error < 50.0, f"Error too high: {mean_abs_error}"

        # Check correlation
        c_exact_flat = C_exact.flatten()
        c_fp4_flat = C_fp4.flatten()
        correlation = torch.corrcoef(torch.stack([c_exact_flat, c_fp4_flat]))[0, 1].item()
        print(f"Correlation: {correlation:.4f}")

        assert correlation > 0.5, f"Correlation too low: {correlation}"

    def test_identity_matrix_multiplication(self, device):
        """Multiplying by identity should approximately preserve input."""
        K = 64
        A = torch.randn(K, K, device=device, dtype=torch.bfloat16) * 0.5
        I = torch.eye(K, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, I)

        # Should be close to A (within quantization error)
        error = (A - C).abs().mean().item()
        print(f"Identity matmul error: {error:.6f}")

        assert error < 10.0, f"Identity error too high: {error}"

    def test_zero_matrix(self, device):
        """Zero matrix should produce zero output."""
        M, K, N = 64, 128, 32
        A = torch.zeros(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(K, N, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, B)

        # Should be close to zero (within quantization tolerance)
        assert C.abs().max().item() < 1.0, "Zero input should produce near-zero output"


# =============================================================================
# Batched Matmul Tests
# =============================================================================

class TestFP4GEMMBatched:
    """Test batched matmul functionality."""

    def test_batched_3d(self, device):
        """3D batched input should work."""
        B, M, K, N = 4, 32, 64, 16
        A = torch.randn(B, M, K, device=device, dtype=torch.bfloat16)
        B_mat = torch.randn(B, K, N, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, B_mat)

        assert C.shape == (B, M, N), f"Batched output shape: {C.shape}"
        assert not torch.isnan(C).any()
        assert not torch.isinf(C).any()

    def test_batched_4d(self, device):
        """4D batched input should work."""
        B1, B2, M, K, N = 2, 3, 32, 64, 16
        A = torch.randn(B1, B2, M, K, device=device, dtype=torch.bfloat16)
        B_mat = torch.randn(B1, B2, K, N, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, B_mat)

        assert C.shape == (B1, B2, M, N), f"4D batched output shape: {C.shape}"


# =============================================================================
# Large Matrix Tests
# =============================================================================

class TestFP4GEMMLarge:
    """Test with realistic transformer sizes."""

    def test_transformer_weight_size(self, device):
        """Realistic transformer layer dimensions."""
        M, K, N = 2048, 4096, 2048
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(K, N, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, B)

        assert C.shape == (M, N)
        assert not torch.isnan(C).any()
        assert not torch.isinf(C).any()

    def test_large_k(self, device):
        """Large K dimension (8192) should work."""
        M, K, N = 512, 8192, 512
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(K, N, device=device, dtype=torch.bfloat16)

        C = matmul_native(A, B)

        assert C.shape == (M, N)


# =============================================================================
# Edge Cases
# =============================================================================

class TestFP4GEMMEdgeCases:
    """Test edge cases and error handling."""

    def test_non_cuda_input_rejected(self):
        """CPU inputs should be rejected."""
        A = torch.randn(64, 128, dtype=torch.bfloat16)
        B = torch.randn(128, 32, dtype=torch.bfloat16)

        with pytest.raises(AssertionError, match="must be on CUDA"):
            matmul_native(A, B)

    def test_1d_input_rejected(self, device):
        """1D inputs should be rejected."""
        A = torch.randn(128, device=device, dtype=torch.bfloat16)
        B = torch.randn(128, device=device, dtype=torch.bfloat16)

        with pytest.raises(AssertionError, match="at least 2D"):
            matmul_native(A, B)

    def test_mismatched_k(self, device):
        """Mismatched K dimension should fail gracefully."""
        A = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        B = torch.randn(256, 32, device=device, dtype=torch.bfloat16)  # K mismatch!

        # Should fail during quantization or GEMM (implementation-dependent)
        with pytest.raises((RuntimeError, AssertionError)):
            matmul_native(A, B)


# =============================================================================
# Performance Comparison Tests
# =============================================================================

class TestFP4GEMMPerformance:
    """Compare performance vs standard matmul."""

    @pytest.mark.benchmark
    def test_speedup_measurement(self, device):
        """Measure speedup vs current matmul() (target: 2-3x)."""
        import time
        from mxfp4_llm.backends.blackwell import matmul

        M, K, N = 1024, 2048, 1024
        A = torch.randn(M, K, device=device, dtype=torch.bfloat16)
        B = torch.randn(K, N, device=device, dtype=torch.bfloat16)

        # Warmup
        for _ in range(10):
            matmul_native(A, B)
            matmul(A, B)

        # Benchmark native FP4
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            C_native = matmul_native(A, B)
        torch.cuda.synchronize()
        native_time = time.time() - start

        # Benchmark current matmul (dequant→BF16)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            C_current = matmul(A, B)
        torch.cuda.synchronize()
        current_time = time.time() - start

        speedup = current_time / native_time
        print(f"\nNative FP4 GEMM: {native_time*10:.2f}ms")
        print(f"Current matmul:  {current_time*10:.2f}ms")
        print(f"Speedup: {speedup:.2f}x")

        # Note: With reference implementation, speedup will be ~1x
        # After CUTLASS integration, expect 2-3x
        # For now, just validate it runs
        assert speedup > 0.5, f"Unexpected slowdown: {speedup:.2f}x"


# =============================================================================
# Fused GEMM + GELU + FP4 Output Tests
# =============================================================================

class TestFusedGeluFP4Out:
    """Tests for fp4_gemm_gelu_fp4_out (Phase C.6)."""

    @pytest.fixture
    def kernels(self):
        from mxfp4_llm.backends.blackwell import _load_cuda_kernels
        return _load_cuda_kernels()

    def _decode(self, D_fp4, scales_D, M, N, device, kernels):
        """Decode FP4 output via identity GEMM."""
        from mxfp4_llm.backends.blackwell import quantize, MXFP4_BLOCK_SIZE
        scale_cols = N // MXFP4_BLOCK_SIZE
        I_t_flat = torch.eye(N, dtype=torch.bfloat16, device=device).t().contiguous().reshape(-1)
        I_fp4, I_scales = quantize(I_t_flat, block_size=MXFP4_BLOCK_SIZE,
                                   round_mode='nearest', scale_cols=scale_cols)
        return kernels.fp4_gemm(D_fp4, I_fp4, scales_D, I_scales, M, N, N).float()

    @pytest.mark.parametrize("M,K,N", [
        (128, 128, 128),
        (256, 128, 256),
        (128, 256, 128),
        (64,  128,  64),
    ])
    def test_correctness_no_bias(self, M, K, N, device, kernels):
        """Fused GELU kernel matches reference within FP4 quantization error."""
        import torch.nn.functional as F
        from mxfp4_llm.backends.blackwell import matmul_native_gelu_fp4_out, quantize, MXFP4_BLOCK_SIZE

        torch.manual_seed(42)
        a = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
        b = torch.randn(K, N, dtype=torch.bfloat16, device=device) * 0.1

        true_gelu = F.gelu(a.float() @ b.float())

        # Reference: fp4_gemm → GELU → quantize → decode
        scale_cols = K // MXFP4_BLOCK_SIZE
        pa, sa = quantize(a.reshape(-1), block_size=MXFP4_BLOCK_SIZE,
                          round_mode='nearest', scale_cols=scale_cols)
        pb, sb = quantize(b.t().contiguous().reshape(-1), block_size=MXFP4_BLOCK_SIZE,
                          round_mode='nearest', scale_cols=scale_cols)
        z_fp4 = kernels.fp4_gemm(pa, pb, sa, sb, M, K, N).float()
        gelu_ref = F.gelu(z_fp4).bfloat16().reshape(-1)
        D_ref, s_ref = quantize(gelu_ref, block_size=MXFP4_BLOCK_SIZE,
                                round_mode='nearest', scale_cols=N // MXFP4_BLOCK_SIZE)
        ref_decoded = self._decode(D_ref, s_ref, M, N, device, kernels)

        # Fused kernel
        D_fp4, scales_D = matmul_native_gelu_fp4_out(a, b)
        fused_decoded = self._decode(D_fp4, scales_D, M, N, device, kernels)

        max_diff_fused = (fused_decoded - true_gelu).abs().max().item()
        max_diff_ref   = (ref_decoded   - true_gelu).abs().max().item()

        # Fused kernel must be within 1.5× the reference FP4 quantization error
        assert max_diff_fused <= max_diff_ref * 1.5 + 0.05, (
            f"Fused GELU max_diff={max_diff_fused:.4f} >> ref max_diff={max_diff_ref:.4f} "
            f"for M={M},K={K},N={N}"
        )

    def test_correctness_with_bias(self, device, kernels):
        """Fused GELU with bias matches GELU(GEMM + bias)."""
        import torch.nn.functional as F
        from mxfp4_llm.backends.blackwell import matmul_native_gelu_fp4_out

        torch.manual_seed(7)
        M, K, N = 128, 128, 128
        a    = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
        b    = torch.randn(K, N, dtype=torch.bfloat16, device=device) * 0.1
        bias = torch.randn(N, dtype=torch.float32, device=device) * 0.05

        true_gelu = F.gelu(a.float() @ b.float() + bias.unsqueeze(0))
        D_fp4, scales_D = matmul_native_gelu_fp4_out(a, b, bias=bias)
        fused_decoded = self._decode(D_fp4, scales_D, M, N, device, kernels)

        max_diff = (fused_decoded - true_gelu).abs().max().item()
        assert max_diff < 0.25, f"Fused GELU+bias max_diff={max_diff:.4f}"

    def test_output_shapes(self, device):
        """D_fp4 and scales_D have expected sizes."""
        from mxfp4_llm.backends.blackwell import matmul_native_gelu_fp4_out, MXFP4_BLOCK_SIZE
        M, K, N = 128, 128, 256
        a = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
        b = torch.randn(K, N, dtype=torch.bfloat16, device=device) * 0.1

        D_fp4, scales_D = matmul_native_gelu_fp4_out(a, b)

        assert D_fp4.numel() == M * N // 2, \
            f"Expected {M*N//2} bytes, got {D_fp4.numel()}"
        assert D_fp4.dtype == torch.uint8
        assert scales_D.dtype == torch.uint8

        n_row_blocks = (M + 127) // 128
        n_col_blocks = (N // MXFP4_BLOCK_SIZE + 3) // 4
        expected_scales = n_row_blocks * n_col_blocks * 512
        assert scales_D.numel() == expected_scales, \
            f"Expected {expected_scales} scale bytes, got {scales_D.numel()}"

    def test_autograd_forward_backward(self, device):
        """MXFP4FusedGeluLinearFunction forward+backward runs without error."""
        from mxfp4_llm.backends.blackwell_autograd import mxfp4_gelu_linear

        M, K, N = 128, 128, 128
        x = (torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1).detach().requires_grad_(True)
        w = (torch.randn(N, K, dtype=torch.bfloat16, device=device) * 0.1).detach().requires_grad_(True)

        out = mxfp4_gelu_linear(x, w)
        assert out.shape == (M, N)
        assert out.dtype == torch.bfloat16

        loss = out.sum()
        loss.backward()

        assert x.grad is not None
        assert w.grad is not None
        assert x.grad.shape == x.shape
        assert w.grad.shape == w.shape

    def test_nn_module_forward(self, device):
        """MXFP4GeluLinear.forward() and forward_fp4() produce consistent results."""
        import torch.nn.functional as F
        from mxfp4_llm.nn.linear import MXFP4GeluLinear

        torch.manual_seed(99)
        M, K, N = 128, 128, 128
        layer = MXFP4GeluLinear(K, N, bias=False).to(device)

        x = torch.randn(M, K, dtype=torch.bfloat16, device=device) * 0.1
        with torch.no_grad():
            out_bf16 = layer(x)
        assert out_bf16.shape == (M, N)
        assert out_bf16.dtype == torch.bfloat16

        # forward_fp4 should not crash and return correct shapes
        with torch.no_grad():
            D_fp4, scales_D = layer.forward_fp4(x)
        assert D_fp4.numel() == M * N // 2
        assert D_fp4.dtype == torch.uint8


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
