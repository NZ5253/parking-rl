# Parking RL Environments (Forward & Parallel)

This project provides reinforcement learning environments and training scripts for **autonomous parking** using Stable-Baselines3 (SB3).  
Two variants are included:

- **Forward Parking** → `train_sb3.py`, `view_sb3.py` Trained using PPO
- **Parallel Parking** → `train_sb3.py`, `view_sb3.py` Trained using SAC

Both are built on **Gymnasium**, **Stable-Baselines3**, and **PyTorch**.  
Training agents learn to control a simulated car to successfully park in a target bay without collisions.

---
## Challenge

Currently, Forward parking is working correctly, while parallel parking due to tricky s maneuver challenges, is still under training.

---
## Folder Structure
```
Training/
├── Forward
├──── train_sb3.py
├──── view_sb3.py
├──── parking_env.py
├──── ppo_parking(Training data)
├── Parallel
├──── train_sb3.py
├──── view_sb3.py
├──── parking_env.py
├──── sac_parking(Training data)
├── requirements.txt
└── README.md
```

---

##  Setup (Mint)

### 1. Install system dependencies
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip python3-tk
```

### 2. Create a virtual environment
```bash
cd ~/Downloads/Training
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Upgrade pip
```bash
python -m pip install --upgrade pip setuptools wheel
```

### 4. Install Python requirements
Use the included `requirements.txt`:

```bash
pip install --no-cache-dir -r requirements.txt
```

If you want --Live view:
```bash
pip install stable-baselines3[extra]
```

---

##  Training an Agent

### Parallel Parking (SAC)

First go into respective folder

```bash
python train_sb3.py
```

### Forward Parking (PPO)
```bash
python train_sb3.py
```

You can customize:
| Flag | Description |
|------|--------------|
| `--timesteps` | total training steps |
| `--n-envs` | number of parallel environments |
| `--lr` | learning rate |
| `--gamma` | discount factor |
| `--out` | output folder name |
| `--no-resume` | start fresh (ignore checkpoints) |

Models and logs are automatically saved in:
```
sac_parking/
├── checkpoints/ckpt_*_steps.zip
├── best_model.zip
├── final_model.zip
└── tensorboard logs
```

---

## Viewing

### Auto-detect the latest checkpoint
Just run:
```bash
python view_sb3.py
```

The script automatically loads the newest file from  
`sac_parking/checkpoints/`.

### Specify a model manually
```bash
python view_sb3.py --model sac_parking/best_model.zip
```

Same applies for forward models:
```bash
python view_sb3.py --model ppo_parking/best_model.zip
```

---
#  Parking Demo

![Parallel Parking Demo](training_parallel.gif)
![Forward Parking Demo](training_forward.gif)


---


## TensorBoard
To monitor training progress:
```bash
pip install tensorboard
tensorboard --logdir sac_parking --port 6006
```
Then open [http://localhost:6006](http://localhost:6006) in your browser.

---

## Tips & Notes

- For GPU training, install a CUDA build of PyTorch:
  ```bash
  pip uninstall -y torch
  pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.4.1
  ```
- Use `VecVideoRecorder` (in SB3) for automatic video clips.
- The environment visualization uses **Matplotlib**, so `python3-tk` or another GUI backend (like Qt) is required.
- To run headless (e.g. server), use `--no-render`.

---

## Credits
- Environment, physics & logic: Custom Gymnasium-based car kinematic model  
- Reinforcement learning algorithms: Stable-Baselines3 (PPO & SAC)  
- Visualization: Matplotlib  
- Video export: ImageIO + FFmpeg  

---

###  Example commands summary

| Task | Command                                                 |
|------|---------------------------------------------------------|
| Train parallel agent | `python train_sb3.py --timesteps 2000000`               |
| View latest checkpoint | `python view_sb3.py`                                    |
| View best model | `python view_sb3.py --model sac_parking/best_model.zip` |
| Train forward agent | `python train_sb3.py --timesteps 2000000`               |
| View forward model | `python view_sb3.py --model ppo_parking/best_model.zip` |

