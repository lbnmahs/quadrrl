# QUADRRL

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.2-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://docs.python.org/3/whatsnew/3.11.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![Windows platform](https://img.shields.io/badge/platform-windows--64-orange.svg)](https://www.microsoft.com/en-us/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![License](https://img.shields.io/badge/License-BSD_3_clause-green.svg)](https://opensource.org/license/bsd-3-clause)

![Quadrrl Header](docs/images/QUADRRL.png)

## Overview
**Quadrrl** is a training and benchmarking library for both legged and wheeled-legged quadruped robots. It includes deep reinforcement learning based locomotion training tasks across flat and rough terrains.

The table below shows a list of all the supported quadruped robots:

| Category   | Robot Model         | Environment Name | Image |
|------------|---------------------|------------------------|-------|
| **Legged** | [Anymal C](https://www.anybotics.com/robotics/anymal) | `Quadrrl-Velocity-Rough-Anymal-C-Direct-v0` | <img src="./docs/images/anymal_c.png" alt="anymal_c" width="75"> |
|            | [Anymal D](https://www.anybotics.com/robotics/anymal) | `Quadrrl-Velocity-Rough-Anymal-D-v0` | <img src="./docs/images/anymal_d.png" alt="anymal_d" width="75"> |
|            | [Boston Dynamics Spot](https://bostondynamics.com/products/spot/) | `Quadrrl-Velocity-Rough-Spot-v0` | <img src="./docs/images/spot.png" alt="spot" width="75"> |
|            | [Unitree Go2](https://www.unitree.com/go2) | `Quadrrl-Velocity-Rough-Unitree-Go2-v0` | <img src="./docs/images/unitree_go2.png" alt="unitree_go2" width="75"> |
|            | [Unitree B2](https://www.unitree.com/b2) | `Quadrrl-Velocity-Rough-Unitree-B2-v0` | <img src="./docs/images/unitree_b2.png" alt="unitree_b2" width="75"> |
|            | [Deeprobotics Lite3](https://www.deeprobotics.cn/robot/index/product1.html) | `Quadrrl-Velocity-Rough-Deeprobotics-Lite3-v0` | <img src="./docs/images/deeprobotics_lite3.png" alt="deeprobotics_lite3" width="75"> |
|            | [Zsibot ZSL1](https://www.zsibot.com/zsl1) | `Quadrrl-Velocity-Rough-Zsibot-ZSL1-v0` | <img src="./docs/images/zsibot_zsl1.png" alt="zsibot_zsl1" width="75"> |
| **Legged-Wheeled** | [Unitree Go2W](https://www.unitree.com/go2-w) | `Quadrrl-Velocity-Rough-Unitree-Go2W-v0` | <img src="./docs/images/unitree_go2w.png" alt="unitree_go2w" width="75"> |
|            | [Unitree B2W](https://www.unitree.com/b2-w) | `Quadrrl-Velocity-Rough-Unitree-B2W-v0` | <img src="./docs/images/unitree_b2w.png" alt="unitree_b2w" width="75"> |
|            | [Deeprobotics M20](https://www.deeprobotics.cn/robot/index/lynx.html) | `Quadrrl-Velocity-Rough-Deeprobotics-M20-v0` | <img src="./docs/images/deeprobotics_m20.png" alt="deeprobotics_m20" width="75"> |
|            | [Zsibot ZSL1W](https://www.zsibot.com/zsl1) | `Quadrrl-Velocity-Rough-Zsibot-ZSL1W-v0` | <img src="./docs/images/zsibot_zsl1w.png" alt="zsibot_zsl1w" width="75"> |

## 📋 Prerequisites

- **GPU**: NVIDIA GPU with CUDA support (RTX 3060 or better recommended)
- **CPU**: Multi-core processor (8+ cores recommended)
- **RAM**: 16 GB minimum, 32 GB recommended
- **OS**: Linux (Ubuntu 20.04+) or Windows 10/11 (64-bit)
- **Isaac Lab**: Installed per [official guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
- **Python**: 3.10 or newer

## 📚 Documentation

- **[Installation Guide](docs/INSTALLATION.md)** - Setup instructions
- **[Getting Started](docs/GETTING_STARTED.md)** - Quick start guide
- **[Simulation Videos](docs/DEMOS.md)** - Video demonstrations
- **[Project Structure](docs/STRUCTURE.md)** - Code organization
- **[Training Guide](docs/TRAINING.md)** - Single-agent and multi-agent RL training
- **[Scripts Documentation](scripts/README.md)** - Available scripts and utilities
- **[Notebooks](notebooks/README.md)** - Performance analysis with `rsl_rl_performance.ipynb` (Table I) and `legged_vs_wheeled_performance.ipynb` (LVW / Fair-Morph)
- **[Tasks Documentation](source/quadrrl/quadrrl/tasks/README.md)** - Task architecture



## 🚀 Quick Start

```bash
git clone https://github.com/lbnmahs/quadrrl.git
cd quadrrl
conda activate isaaclab
python -m pip install -e source/quadrrl
python scripts/list_envs.py
python scripts/reinforcement_learning/rsl_rl/train.py \
    --task=Quadrrl-Velocity-Flat-Anymal-C-v0 \
    --num_envs=4096
```

See [Installation Guide](docs/INSTALLATION.md) and [Getting Started Guide](docs/GETTING_STARTED.md) for details.

## 🔬 Reproducing the AIRC 2027 paper

[`revision/airc2027/`](revision/airc2027/README.md) holds the protocol, training and evaluation code, per-seed and per-episode results, and the scripts that build the paper's tables and figures. The figures can be redrawn from the included CSV files without a GPU:

```bash
python revision/airc2027/make_figures.py
```

To retrain, follow the guide in that folder. It pins the exact training commit, because later commits changed observation clipping and added NaN guards.

## 🔧 RL Frameworks

- **RSL-RL** - Default framework with PPO support
- **RL Games** - NVIDIA's RL framework
- **SKRL** - Scikit-learn compatible RL library
- **HARL** - Multi-agent RL framework (experimental; no multi-agent task is registered yet)

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute to Quadrrl.

- Fork the repository, create feature branches, and open pull requests with clear descriptions.
- Run `pre-commit run --all-files` before submitting changes.
- Add tests or evaluation scripts when introducing new environments or reward structures.
- Update documentation when you add new tasks or major capabilities.

## 📖 Citation

If you use Quadrrl in your research, please cite:

```bibtex
@misc{mahihu2026quadrrl,
  title={QUADRRL: Rethinking Cross-Morphology Benchmarking for Reinforcement-Learned Quadruped Locomotion},
  author={Mahihu, Laban and Helal, Manal},
  year={2026},
  note={Submitted to Artificial Intelligence, Robotics, and Control (AIRC 2027)},
  url={https://github.com/lbnmahs/quadrrl}
}
```

## 📄 License

This project is licensed under the BSD-3-Clause License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

Special thanks to Dr. Manal Helal for her guidance and advice. See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for a complete list of acknowledgments.

## 📚 Resources & Inspiration

- [NVIDIA Isaac Lab Documentation](https://isaac-sim.github.io/IsaacLab/)
- [HARL Framework](https://github.com/PKU-MARL/HARL)
- [Robot Lab](https://github.com/fan-ziqi/robot_lab)