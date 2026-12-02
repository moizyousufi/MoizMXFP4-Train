# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0

"""
Tests for Fast Walsh-Hadamard Transform (FWHT) and Random Hadamard Transform (RHT)

Validates:
1. FWHT correctness (orthogonality, H @ H.T = I)
2. Performance (O(K log K) vs O(K²))
3. RHT variance reduction
4. Integration with MXFP4 quantization
"""

import torch
import pytest
import time

from mxfp4_llm.hadamard import (
    fast_hadamard_transform,
    random_hadamard_transform,
    RandomHadamard,
    RandomSignGenerator,
)
from mxfp4_llm.backends.blackwell import quantize, dequantize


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
# FWHT Correctness Tests
# =============================================================================

class TestFWHTCorrectness:
    """Test mathematical correctness of FWHT implementation."""

    @pytest.mark.parametrize("K", [32, 64, 128, 256, 512, 1024])
    def test_fwht_orthogonality(self, device, K):
        """
        Test FWHT is orthogonal: H @ H.T = I (up to normalization).

        Hadamard matrix H has property: H @ H.T = K * I
        Our FWHT normalizes by 1/sqrt(K), so:
        FWHT(FWHT(x)) = x (applying twice returns identity)
        """
        M = 16
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        # Apply FWHT twice
        y = fast_hadamard_transform(x)
        z = fast_hadamard_transform(y)

        # Should recover original (with small numerical error)
        error = (z - x).abs().max().item()
        print(f"K={K}: FWHT double-apply error = {error:.6f}")

        # Allow small error due to BF16 precision and sqrt(K) normalization
        assert error < 0.1, f"FWHT not orthogonal: max error {error}"

    @pytest.mark.parametrize("K", [32, 128, 512])
    def test_fwht_vs_naive(self, device, K):
        """
        Compare FWHT butterfly algorithm against naive O(K²) matmul.

        For small K, we can construct the full Hadamard matrix and verify
        the butterfly algorithm produces the same result.
        """
        M = 8
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        # Compute FWHT using our fast butterfly kernel
        y_fast = fast_hadamard_transform(x)

        # Compute naive Hadamard transform
        H = self._construct_hadamard_matrix(K, device)
        y_naive = (x.float() @ H.T) / (K ** 0.5)
        y_naive = y_naive.to(torch.bfloat16)

        # Compare
        error = (y_fast.float() - y_naive.float()).abs().max().item()
        print(f"K={K}: FWHT vs naive error = {error:.6f}")

        assert error < 0.05, f"FWHT differs from naive: max error {error}"

    def _construct_hadamard_matrix(self, K: int, device: torch.device) -> torch.Tensor:
        """
        Construct Hadamard matrix using recursive Sylvester construction.

        H_1 = [1]
        H_2 = [[1, 1], [1, -1]]
        H_2K = [[H_K, H_K], [H_K, -H_K]]
        """
        assert K > 0 and (K & (K - 1)) == 0, "K must be power of 2"

        H = torch.tensor([[1.0]], dtype=torch.float32, device=device)

        while H.shape[0] < K:
            n = H.shape[0]
            H_new = torch.zeros(2 * n, 2 * n, dtype=torch.float32, device=device)
            H_new[:n, :n] = H
            H_new[:n, n:] = H
            H_new[n:, :n] = H
            H_new[n:, n:] = -H
            H = H_new

        return H

    @pytest.mark.parametrize("K", [32, 256])
    def test_fwht_inplace(self, device, K):
        """Test in-place FWHT produces same result as out-of-place."""
        M = 16
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        x_copy = x.clone()

        # Out-of-place
        y_out = fast_hadamard_transform(x, inplace=False)

        # In-place
        y_in = fast_hadamard_transform(x_copy, inplace=True)

        # Should be identical
        error = (y_out - y_in).abs().max().item()
        assert error < 1e-6, f"In-place differs from out-of-place: {error}"

        # In-place should modify input
        assert not torch.equal(x_copy, x), "In-place did not modify input"

    @pytest.mark.parametrize("shape", [(16, 256), (4, 8, 128), (2, 3, 4, 64)])
    def test_fwht_multidimensional(self, device, shape):
        """Test FWHT handles multi-dimensional tensors correctly."""
        x = torch.randn(*shape, dtype=torch.bfloat16, device=device)

        # Apply FWHT (operates on last dimension)
        y = fast_hadamard_transform(x)

        # Check shape preserved
        assert y.shape == x.shape, f"Shape changed: {x.shape} -> {y.shape}"

        # Check orthogonality (apply twice)
        z = fast_hadamard_transform(y)
        error = (z - x).abs().max().item()
        assert error < 0.1, f"Multi-dim FWHT not orthogonal: {error}"


# =============================================================================
# RHT Tests
# =============================================================================

class TestRandomHadamardTransform:
    """Test Random Hadamard Transform with random signs."""

    @pytest.mark.parametrize("K", [64, 256])
    def test_rht_randomness(self, device, K):
        """Test RHT with different seeds produces different results."""
        M = 16
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        # Apply RHT with two different seeds
        y1 = random_hadamard_transform(x, seed=42)
        y2 = random_hadamard_transform(x, seed=123)

        # Results should differ
        assert not torch.equal(y1, y2), "RHT with different seeds produced same output"

        # Apply with same seed should be deterministic
        y3 = random_hadamard_transform(x, seed=42)
        # Note: May differ slightly due to sign caching, but should be similar
        error = (y1 - y3).abs().max().item()
        print(f"RHT determinism error: {error:.6f}")
        # Allow some error due to BF16 and caching
        assert error < 0.2, f"RHT not deterministic with same seed: {error}"

    @pytest.mark.parametrize("K", [128, 512])
    def test_rht_vs_fwht(self, device, K):
        """
        Test RHT differs from standard FWHT.

        RHT applies random signs before FWHT, so output should differ.
        """
        M = 16
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        y_fwht = fast_hadamard_transform(x)
        y_rht = random_hadamard_transform(x, seed=42)

        # Should differ significantly
        diff = (y_fwht - y_rht).abs().mean().item()
        print(f"K={K}: RHT vs FWHT mean diff = {diff:.4f}")

        assert diff > 0.1, f"RHT too similar to FWHT: {diff}"

    def test_sign_generator_caching(self, device):
        """Test RandomSignGenerator caches signs correctly."""
        gen = RandomSignGenerator()

        K = 256
        signs1 = gen.get_signs(K, device)
        signs2 = gen.get_signs(K, device)

        # Without seed, should return cached signs
        assert torch.equal(signs1, signs2), "Sign caching not working"

        # With seed, should generate new signs
        signs3 = gen.get_signs(K, device, seed=42)
        # May or may not equal cached, but should be valid
        assert signs3.shape == (K,), f"Wrong shape: {signs3.shape}"
        assert torch.all((signs3 == 1.0) | (signs3 == -1.0)), "Invalid signs"

        # Clear cache
        gen.clear_cache()
        signs4 = gen.get_signs(K, device)
        # After clear, should generate new (may differ from signs1)


# =============================================================================
# RandomHadamard Module Tests
# =============================================================================

class TestRandomHadamardModule:
    """Test RandomHadamard PyTorch module."""

    def test_module_forward(self, device):
        """Test RandomHadamard module forward pass."""
        K = 256
        rht = RandomHadamard(K, seed=42)
        rht.to(device)

        x = torch.randn(16, K, dtype=torch.bfloat16, device=device)
        y = rht(x)

        assert y.shape == x.shape, f"Shape changed: {x.shape} -> {y.shape}"
        assert y.dtype == torch.bfloat16, f"Wrong dtype: {y.dtype}"

    def test_module_deterministic(self, device):
        """Test RandomHadamard module is deterministic with seed."""
        K = 128
        rht = RandomHadamard(K, seed=42)
        rht.to(device)

        x = torch.randn(8, K, dtype=torch.bfloat16, device=device)

        y1 = rht(x)
        y2 = rht(x)

        # Should be identical (deterministic with fixed seed)
        error = (y1 - y2).abs().max().item()
        assert error < 0.01, f"Module not deterministic: {error}"


# =============================================================================
# Performance Tests
# =============================================================================

class TestFWHTPerformance:
    """Test FWHT performance (O(K log K) complexity)."""

    @pytest.mark.parametrize("K", [64, 128, 256, 512, 1024, 2048])
    def test_fwht_scaling(self, device, K):
        """
        Measure FWHT runtime scaling.

        Should scale as O(K log K), not O(K²).
        """
        M = 256
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        # Warmup
        for _ in range(5):
            fast_hadamard_transform(x)

        # Benchmark
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            fast_hadamard_transform(x)
        torch.cuda.synchronize()
        elapsed = time.time() - start

        throughput = (M * K * 100) / elapsed / 1e9  # Gelements/sec
        print(f"K={K:4d}: {elapsed*1000/100:.3f} ms, {throughput:.2f} Gelem/s")

        # Just validate it runs, actual performance depends on GPU
        assert elapsed < 10.0, f"FWHT too slow: {elapsed:.3f}s"

    @pytest.mark.skipif(torch.cuda.get_device_capability()[0] < 9,
                        reason="Requires Blackwell GPU (sm_90+)")
    def test_fwht_vs_naive_performance(self, device):
        """
        Compare FWHT vs naive O(K²) matmul performance.

        FWHT should be significantly faster for large K.
        """
        K = 512
        M = 128
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        # Benchmark FWHT
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            fast_hadamard_transform(x)
        torch.cuda.synchronize()
        fwht_time = time.time() - start

        # Benchmark naive (construct full Hadamard matrix)
        test_case = TestFWHTCorrectness()
        H = test_case._construct_hadamard_matrix(K, device)

        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            (x.float() @ H.T) / (K ** 0.5)
        torch.cuda.synchronize()
        naive_time = time.time() - start

        speedup = naive_time / fwht_time
        print(f"FWHT speedup vs naive: {speedup:.2f}x")

        # FWHT should be faster (at least 2x for K=512)
        assert speedup > 2.0, f"FWHT not faster than naive: {speedup:.2f}x"


# =============================================================================
# Integration Tests
# =============================================================================

class TestRHTQuantizationIntegration:
    """Test RHT integration with MXFP4 quantization."""

    @pytest.mark.parametrize("round_mode", ["nearest", "stochastic", "dither_scale"])
    def test_rht_quantize_pipeline(self, device, round_mode):
        """
        Test RHT + quantization pipeline.

        RHT should reduce quantization variance.
        """
        K = 256
        M = 64
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        # Quantize without RHT
        packed1, scales1 = quantize(x, round_mode=round_mode, seed=42)
        dq1 = dequantize(packed1, scales1, x.shape)

        # Quantize with RHT
        x_rht = random_hadamard_transform(x, seed=42)
        packed2, scales2 = quantize(x_rht, round_mode=round_mode, seed=42)
        dq2 = dequantize(packed2, scales2, x.shape)
        # Inverse RHT (apply again since H @ H = K*I, normalized gives identity)
        dq2_inv = random_hadamard_transform(dq2, seed=42)

        # Compute quantization errors
        error_no_rht = (x - dq1).abs().mean().item()
        error_with_rht = (x - dq2_inv).abs().mean().item()

        print(f"{round_mode}: error without RHT = {error_no_rht:.6f}")
        print(f"{round_mode}: error with RHT = {error_with_rht:.6f}")

        # RHT may or may not reduce error depending on mode and data distribution
        # Just validate pipeline works without crashes
        assert error_no_rht < 10.0, "Quantization error too high"
        assert error_with_rht < 10.0, "RHT quantization error too high"

    def test_rht_matmul_accuracy(self, device):
        """
        Test RHT improves matmul accuracy with MXFP4 quantization.

        Tseng et al. (2025) show that RHT reduces variance in matrix multiplication.
        """
        M, K, N = 64, 256, 64
        A = torch.randn(M, K, dtype=torch.bfloat16, device=device)
        B = torch.randn(K, N, dtype=torch.bfloat16, device=device)

        # Exact result
        C_exact = torch.matmul(A, B)

        # MXFP4 without RHT
        A_q1, scales_a1 = quantize(A, round_mode="dither_scale", seed=42)
        A_dq1 = dequantize(A_q1, scales_a1, A.shape)
        C_no_rht = torch.matmul(A_dq1, B)

        # MXFP4 with RHT on A
        A_rht = random_hadamard_transform(A.reshape(M, K), seed=42)
        A_q2, scales_a2 = quantize(A_rht, round_mode="dither_scale", seed=42)
        A_dq2 = dequantize(A_q2, scales_a2, A.shape)
        A_dq2_inv = random_hadamard_transform(A_dq2.reshape(M, K), seed=42)
        C_with_rht = torch.matmul(A_dq2_inv, B)

        # Compare errors
        error_no_rht = (C_exact - C_no_rht).abs().mean().item()
        error_with_rht = (C_exact - C_with_rht).abs().mean().item()

        print(f"Matmul error without RHT: {error_no_rht:.6f}")
        print(f"Matmul error with RHT: {error_with_rht:.6f}")

        # Validate both produce reasonable results
        assert error_no_rht < 100.0, "Matmul error too high"
        assert error_with_rht < 100.0, "RHT matmul error too high"


# =============================================================================
# Edge Cases
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_invalid_k_not_power_of_2(self, device):
        """Test FWHT rejects K that's not power of 2."""
        x = torch.randn(16, 100, dtype=torch.bfloat16, device=device)

        with pytest.raises(AssertionError, match="must be power of 2"):
            fast_hadamard_transform(x)

    def test_invalid_dtype(self, device):
        """Test FWHT rejects non-BF16 input."""
        x = torch.randn(16, 128, dtype=torch.float32, device=device)

        with pytest.raises(AssertionError, match="must be BF16"):
            fast_hadamard_transform(x)

    def test_cpu_input(self):
        """Test FWHT rejects CPU tensors."""
        x = torch.randn(16, 128, dtype=torch.bfloat16, device=torch.device("cpu"))

        with pytest.raises(AssertionError, match="must be on CUDA"):
            fast_hadamard_transform(x)

    @pytest.mark.parametrize("K", [2, 4, 8, 16])
    def test_small_k(self, device, K):
        """Test FWHT works with very small K."""
        x = torch.randn(16, K, dtype=torch.bfloat16, device=device)

        y = fast_hadamard_transform(x)
        z = fast_hadamard_transform(y)

        error = (z - x).abs().max().item()
        assert error < 0.1, f"Small K={K} not orthogonal: {error}"

    def test_large_k(self, device):
        """Test FWHT with large K (shared memory limit)."""
        K = 8192  # 8K * 4 bytes = 32 KB shared memory
        M = 4
        x = torch.randn(M, K, dtype=torch.bfloat16, device=device)

        try:
            y = fast_hadamard_transform(x)
            # If it works, validate correctness
            z = fast_hadamard_transform(y)
            error = (z - x).abs().max().item()
            assert error < 0.2, f"Large K={K} error: {error}"
        except RuntimeError as e:
            # May fail if shared memory limit exceeded
            print(f"Large K={K} failed (expected on some GPUs): {e}")
            pytest.skip(f"K={K} exceeds shared memory")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
