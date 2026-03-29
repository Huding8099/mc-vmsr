# MC-VMSR: Neural Monotone Operators for Multi-View Super-Resolution

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Research-green.svg)]()

Official implementation of **"Neural Monotone Operators for Multi-View Super-Resolution"** (Submitted to SIAM Journal on Imaging Sciences).

&gt; **TL;DR**: We establish convergence guarantees for 3DGS-based super-resolution through monotone operator theory, using verified Input-Convex Neural Networks (ICNN) for regularization.

## Key Features

- ✅ **Theoretical Guarantees**: First 3DGS method with proven linear convergence (Theorem 3.5)
- ✅ **Verified Monotone Regularization**: ICNN-based architecture with monotonicity by construction
- ✅ **Domain Mismatch Resolution**: Adjoint operator $R^*$ handling parameter-to-image space mapping
- ✅ **Sparse-View Robust**: Validated on 3-8 view settings with measured monotonicity modulus

## Requirements

- Python &gt;= 3.9
- CUDA &gt;= 11.8
- PyTorch &gt;= 2.0.0
- 1x NVIDIA GPU with &gt;= 24GB VRAM (RTX 4090 or A100 recommended)

## Installation

```bash
# Clone repository
git clone https://github.com/Huding8099/mc-vmsr.git
cd mc-vmsr

# Create conda environment
conda create -n mc-vmsr python=3.10
conda activate mc-vmsr

# Install PyTorch (adjust cuda version as needed)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt

# Install diff-gaussian-rasterization (3DGS submodule)
pip install submodules/diff-gaussian-rasterization
```

## Quick Start

### 1. Data Preparation

Download Blender dataset (Synthetic NeRF):

```bash
# Download from original NeRF paper or use provided script
python scripts/download_blender.py --scenes chair drums lego --output data/blender/
```

Or use dummy data for quick testing:

```bash
# Use dummy dataset (no download required)
python train.py --config configs/blender_4view.yaml --source_path dummy --use_dummy
```

### 2. Training (4-view Super-Resolution)

```bash
python train.py \
  --config configs/blender_4view.yaml \
  --source_path data/blender/lego \
  --model_path output/lego_4view \
  --resolution 2  # 2x super-resolution
```

### 3. Verify Theoretical Conditions (Figure 1)

```bash
# Reproduce monotonicity modulus and convergence rate analysis (Theorem 3.5 & Lemma 2.4)
python experiments/exp1_verify_monotonicity.py \
  --checkpoint output/lego_4view/chkpnt_30000.pth \
  --scene lego \
  --num_views 4 \
  --output_dir experiments/results

# Or test with dummy data (no checkpoint required)
python experiments/exp1_verify_monotonicity.py --use_dummy --output_dir experiments/results
```

## Reproducing Main Results

### Table 1: Impact of View Sparsity on Monotonicity

Test with different numbers of input views (3, 4, 6, 8) to verify the correlation between $\mu (\theta_{g })$ and reconstruction quality:

```bash
for n in 3 4 6 8; do
  python experiments/exp1_verify_monotonicity.py \
    --checkpoint output/lego_${n}view/chkpnt_30000.pth \
    --scene lego \
    --num_views $n \
    --output_dir experiments/results
done
```

### Figure 1: Monotonicity Modulus & Convergence Rate

The `exp1_verify_monotonicity.py` script generates both subfigures:

- **Left**: Monotonicity modulus $\mu (\theta_{g } ^k)$  over iterations (Lemma 2.4)
- **Right**: Empirical vs theoretical convergence rate $\rho =(1+\gamma \mu _{T} ) ^{-1}$  (Theorem 3.5)

Output: `experiments/results/figure1_lego_4view.png`

### Table 3: Ablation Study (Monotonicity vs Lipschitz)

Compare ICNN-based monotone regularization vs Lipschitz-constrained networks:

```bash
python train.py --config configs/blender_4view.yaml --regularizer icnn  # Ours
python train.py --config configs/blender_4view.yaml --regularizer lipschitz  # Baseline
```

## Project Structure

```plain
mc-vmsr/
├── configs/
│   └── blender_4view.yaml          # Training configuration (Sec 4.1)
├── experiments/
│   └── exp1_verify_monotonicity.py # Theoretical verification (Figure 1, Sec 4.2)
├── src/
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── blender_dataset.py      # Blender data loader with sparse view selection
│   ├── models/
│   │   ├── __init__.py
│   │   └── icnn_regularizer.py     # ICNN monotone regularizer (Eq. 2, Sec 3.1)
│   ├── optimization/
│   │   ├── __init__.py
│   │   └── proximal_gradient.py    # Proximal gradient descent (Theorem 3.5)
│   ├── rendering/
│   │   ├── __init__.py
│   │   └── gaussian_renderer.py    # 3DGS renderer R and adjoint R* (Sec 2.1)
│   └── utils/
│       ├── __init__.py
│       ├── image_utils.py          # PSNR, SSIM, LPIPS metrics
│       └── monotonicity_check.py   # Monotonicity verification (Lemma 2.4)
├── train.py                        # Main training script (Algorithm 1)
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Key Implementation Details

### Monotone Operator Network (Eq. 2)

Located in `src/models/icnn_regularizer.py`:

- 4-layer ICNN with 256 hidden units (non-negative weights)
- Strong monotonicity term $\lambda _{c}C$  with $\lambda _{c} \ge 0.01$ 
- Weight projection after each update to ensure convexity

### Proximal Gradient Algorithm (Theorem 3.5)

Located in `src/optimization/proximal_gradient.py`:

- Step size *γ*∈(0,2/*L*)  with *L*=2*λ*max(*W*) 
- Contraction rate $\rho =(1+\gamma \mu _{T} ) ^{-1}$  verified empirically in `exp1_verify_monotonicity.py`

### Adjoint Operator (Lemma 2.4)

Located in `src/rendering/gaussian_renderer.py`:

- Implements $R^{*}:L^{2}(\Omega )  \to \mathbb{R} ^{3N}$  via `compute_adjoint()`
- Verifies strong monotonicity: $\mu (\theta _{g})=\lambda _{min}(R^{*}R)>0 $

## Citation

If you find this work useful, please cite:

```bibtex
@article{mcvmsr2025,
  title={Neural Monotone Operators for Multi-View Super-Resolution},
  author={Anonymous Authors},
  journal={Submitted to SIAM Journal on Imaging Sciences},
  year={2025}
}
```

## Acknowledgements

This codebase is built upon:

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) for differentiable rendering
- [Input Convex Neural Networks](https://github.com/locuslab/icnn) for convex potential parameterization
