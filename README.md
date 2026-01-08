# RoboDiffusion-Lite: Simplified Implementation of Diffusion Policies & Supervised Learning Algorithms (Based on RoboMimic)

## Project Overview
This repository provides a **lightweight, learner-friendly implementation** of diffusion policies and classic supervised learning algorithms for robotic manipulation, built on top of the [RoboMimic](https://github.com/ARISE-Initiative/robomimic) framework.

The core goal of this project is to **demystify complex robotic learning algorithms** (especially diffusion policies) by stripping away production-level optimizations (e.g., distributed training, large-scale dataset pipelines) and retaining only the core logical components. It is designed for students, researchers, and enthusiasts to quickly understand the working principles of these algorithms through readable code and minimal dependencies.


## Core Features
1. **Simplified Diffusion Policy**
   - Implements the core logic of diffusion-based robotic manipulation policies (including noise scheduling, denoising network, and sampling pipeline)
   - Removes redundant engineering code (e.g., multi-GPU support) to highlight algorithmic essence
   - Compatible with small-scale RoboMimic datasets (e.g., `SquareInsertion` task) for fast testing

2. **Classic Supervised Learning Algorithms**
   - Re-implements foundational supervised/imitation learning methods for robotics:
     - Behavior Cloning (BC): Direct policy learning from expert demonstrations
     - BC-RNN: Sequence-based behavior cloning with recurrent neural networks
   - Aligns with RoboMimic's API style for easy comparison between algorithms

3. **Learner-Oriented Design**
   - Detailed inline comments explaining key algorithmic steps (e.g., diffusion denoising process, BC loss calculation)
   - Minimal dependency configuration (avoids heavy production libraries)
   - Clear script structure for quick training/inference testing


## Environment Setup
This project relies on a minimal subset of RoboMimic's dependencies. Follow these steps to configure the environment:

### Prerequisites
- Operating System: Ubuntu 20.04+/Windows 10+ (Linux is recommended for RoboMimic compatibility)
- Python Version: 3.8–3.10 (consistent with RoboMimic's supported versions)
- Conda: For environment isolation


### Installation Steps
1. Create and activate a conda environment
```bash
conda create -n robodiffusion-lite python=3.9 -y
conda activate robodiffusion-lite
```
2. Install core dependencies
```bash
# Install PyTorch (match CUDA version of your system; example for CUDA 11.7)
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu117

# Install RoboMimic (lightweight version)
pip install robomimic==0.4.1

# Install additional dependencies for diffusion policies
pip install diffusers==0.20.2 numpy==1.24.3 matplotlib==3.7.1
```
Directory Structure
```bash
RoboDiffusion-Lite/
├── configs/                # Algorithm/dataset configuration files
│   ├── diffusion_policy/   # Diffusion policy configs (per task)
│   └── bc_policy/          # Behavior cloning configs (per task)
├── scripts/                # Training/inference scripts
│   ├── train_diffusion_policy.py
│   ├── train_bc_policy.py
│   └── infer_diffusion_policy.py
├── algorithms/             # Core algorithm implementations
│   ├── diffusion/          # Simplified diffusion policy logic
│   └── supervised/         # BC/BC-RNN implementations
├── utils/                  # Helper functions (dataset loading, visualization)
└── data/                   # Default directory for RoboMimic datasets
```

Notes
This is a learning-focused implementation—it is not optimized for production (e.g., no distributed training, limited scalability to large datasets).
The diffusion policy here uses a simplified noise scheduling pipeline (compared to state-of-the-art methods) to prioritize readability.
For compatibility issues (e.g., RoboMimic dataset loading), refer to the official RoboMimic documentation.
