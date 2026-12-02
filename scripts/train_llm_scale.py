#!/usr/bin/env python3
# Copyright (c) 2026 Moiz Yousufi
# SPDX-License-Identifier: Apache-2.0
"""
Phase 4.2: LLM-Scale Training Experiment

Delegates to train_comparison.py, which implements the full experiment with:
  - MXFP4Linear (cached weights via sync_weights(), not re-quantized every forward)
  - Three modes: BF16, FP4-nearest (hardware), FP4-stochastic (hardware, unbiased)
  - wall-clock timing with torch.cuda.synchronize() barriers
  - Memory tracking (static params+optimizer vs dynamic per-step peak)

Results saved to: phase4_llm_scale_results.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from train_comparison import main

if __name__ == '__main__':
    main()
