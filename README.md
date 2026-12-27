# Barrier-Inspired Reward Shaping for Quadruped Locomotion on the Unitree Go1

An independent reproduction, in Isaac Lab and on a real Unitree Go1, of the quadruped experiment (Section VI) of:

> **Barrier Functions Inspired Reward Shaping for Reinforcement Learning**
> Nilaksh\*, Abhishek Ranjan\*, Shreenabh Agrawal\*, Aayush Jain, Pushpak Jagtap, Shishir Kolathaya (\*equal contribution)
> IEEE International Conference on Robotics and Automation (ICRA), 2024, pp. 10807–10813
> [Paper (IEEE)](https://doi.org/10.1109/ICRA57147.2024.10610391) · [arXiv:2403.01410](https://arxiv.org/abs/2403.01410) · [Authors' code](https://github.com/Safe-RL-IISc/barrier_shaping)

**The method and the paper belong to the authors above.** This repository is a reproduction by Rizabek Alpamys. It is not
the official implementation, and the paper's authors have not reviewed or endorsed it. See
[Credits and licenses](#credits-and-licenses) before reusing or redistributing anything here.

| | | |
|---|---|---|
| ![Go1 walking, clip 1](IMG_8786.gif) | ![Go1 walking, clip 2](IMG_8787.gif) | ![Go1 walking, clip 3](IMG_8788.gif) |

*Policies from this repository walking on the real Go1.*

## Contents

- [What this project does](#what-this-project-does)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Training the policy](#training-the-policy)
- [Evaluation and simulation videos](#evaluation-and-simulation-videos)
- [Deploying on the real Go1](#deploying-on-the-real-go1)
- [Differences from the paper](#differences-from-the-paper)
- [Credits and licenses](#credits-and-licenses)
- [Citation](#citation)

## What this project does

The paper adds a reward term built from a barrier function *h*, which is positive while the robot is inside a safe set and
drops steeply at its edge:

```
r = r_vanilla + r_BF,    r_BF = dh/dt + γ·h
h = Σ_j A · (1 − exp(B·(s_j − s_max)) − exp(B·(s_min − s_j)))      (exponential barrier, summed over the 12 joints)
```

In this reproduction the terms are combined with walk-these-ways' multiplicative rule instead of a plain sum (see
[Differences from the paper](#differences-from-the-paper)).

Three PPO policies are trained with identical settings except for the reward:

| Policy | Reward |
|---|---|
| Vanilla | Velocity, yaw-rate, pitch and height tracking, plus gait and safety terms |
| Angle barrier | Vanilla + barrier on the joint angles |
| Angle + velocity barriers | Vanilla + barriers on the joint angles and joint velocities |

Each policy runs at 50 Hz and outputs joint-position targets. It trots while following commands for forward and lateral
velocity, yaw rate, body pitch and body height.

The policies are trained in two versions:

| | Simulation study ("batch 9") | Sim-to-real ("batch 10") |
|---|---|---|
| Purpose | Reproduce the paper's comparison | Policies for the real robot |
| Domain randomization, sensor noise, 30 ms delay | No | Yes |
| Seeds per policy | 3 | 1 |
| Task names | `BF-Go1-TrotNR-*` | `BF-Go1-TrotDR-*` |
| Results folder | `isaaclab_bf/results/` | `isaaclab_bf/results_sim_to_real/` |

## Results

Barrier policies relative to vanilla, each written as *angle barrier / angle + velocity barriers*. Measured over 1024
environments × one 20 s episode per seed, at nominal physics:

| Metric | Simulation study (3 seeds) | Sim-to-real (1 seed) |
|---|---|---|
| Energy per episode | −41% / −46% | −19% / −21% |
| Action change per step | −26% / −34% | −14% / −15% |
| Peak action | −10% / −20% | +2% / −8% |
| Time near a joint limit | −92% / −90% | −63% / −76% |
| Velocity tracking error² | −24% / −10% | +6% / +6% |
| Yaw-rate tracking error² | −71% / −31% | −12% / −16% |
| Pitch tracking error² | −56% / −30% | +16% / +59% |
| Height tracking error² | −18% / −18% | +2% / +2% |

How to read these numbers:

- In the simulation study, both barrier policies beat vanilla on every metric. Part of the tracking gain comes from vanilla
  falling more often; on episodes without a fall, velocity tracking is level.
- With domain randomization the barriers still save energy and keep the joints away from their limits, but by less, and
  pitch tracking gets worse. Randomization alone already makes vanilla much smoother (3900 J down to 1782 J per episode).
- The sim-to-real results come from one seed. Treat differences within about 10% as unresolved.
- These are all simulation measurements. No energy or tracking comparison from the real robot is reported here.

| | Metrics | Posture, gait and energy by joint | Side-by-side video |
|---|---|---|---|
| Simulation study | [eval_metrics.md](isaaclab_bf/results/eval_metrics.md) | [analysis.md](isaaclab_bf/results/analysis.md) | [video](isaaclab_bf/results/vanilla_vs_barrier.mp4) |
| Sim-to-real | [eval_metrics.md](isaaclab_bf/results_sim_to_real/eval_metrics.md) | [analysis.md](isaaclab_bf/results_sim_to_real/analysis.md) | [video](isaaclab_bf/results_sim_to_real/vanilla_vs_barrier.mp4) |

## Repository layout

```
BF_Inspired_Reward_Shaping/
├── isaaclab_bf/                  training, evaluation, figures and videos (Isaac Lab)
│   ├── bf_go1/                   the task: environment configs, rewards, barriers, gait clock, randomization
│   ├── train.py                  PPO training
│   ├── rollout.py                evaluation, command sweep, trajectory recording, policy export
│   ├── diag_*.py                 fall check, 200 Hz joint traces, energy by joint
│   ├── make_video.py, plot_*.py, summarize.py, analyze.py, fall_summary.py     videos, figures, tables
│   ├── run_batch9.sh, run_vanilla5k.sh, post_all9.sh     simulation study, start to finish
│   ├── run_batch10.sh, post_all10.sh                     sim-to-real, start to finish
│   ├── logs/rsl_rl/bf_go1/       trained checkpoints and TensorBoard logs
│   └── results/, results_sim_to_real/
├── go1_ros2_ws/                  ROS 2 workspace for the real robot
│   ├── src/go1_bridge/           C++ bridge to the Unitree SDK at 500 Hz, with the safety supervisor
│   ├── src/go1_policy/           Python policy node at 50 Hz, MuJoCo stand-in, monitor, exported policies
│   ├── src/go1_msgs/             message definitions
│   └── tools/                    network setup, policy conversion, simulation test
├── IMG_878*.gif                  the policies on the real Go1
└── BF_Inspired_Reward_Shaping.pdf, BF_Inspired_Reward_Shaping_Summary.pdf     the paper and a summary of it
```

The published repository contains the final weights of the eight policies shown in the videos: all four sim-to-real policies, and
from the simulation study vanilla seed 1 (2500 and 5000 iterations), angle barrier seed 2 and angle + velocity barriers seed 3.
Evaluation results are included for every seed. `run_batch9.sh` retrains the six policies whose weights are missing.

## Installation

Tested on Ubuntu with an NVIDIA RTX 2080 Ti (11 GB). The scripts expect Miniconda in `~/miniconda3` and these environment
names; if yours differ, change the `PY` and `MJPY` lines at the top of the `.sh` files.

| Environment | Used for | Main packages |
|---|---|---|
| `isaaclab` (Python 3.11) | Training, evaluation, most figures | Isaac Sim 5.1.0, Isaac Lab 2.3.2, rsl-rl-lib 3.1.2, PyTorch 2.7.0, tbparse, onnxruntime |
| `mjrender` (Python 3.11) | Videos, Fig. 9 and Fig. 10 | mujoco, matplotlib, imageio, imageio-ffmpeg, pillow |
| `go1sim` (Python 3.10) | MuJoCo stand-in for the robot | mujoco 3.2.7, numpy < 2, pyyaml |
| ROS 2 Humble (system Python) | Robot deployment | numpy, pyyaml |

**1. Isaac Lab.** Follow the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/) for version **v2.3.2**
with Isaac Sim **5.1.0**, in a conda environment named `isaaclab`. Then add the two extra packages:

```bash
~/miniconda3/envs/isaaclab/bin/pip install tbparse onnxruntime
```

**2. Video rendering:**

```bash
conda create -n mjrender python=3.11
~/miniconda3/envs/mjrender/bin/pip install mujoco numpy matplotlib imageio imageio-ffmpeg pillow
```

**3. Robot deployment (optional).** Install [ROS 2 Humble](https://docs.ros.org/en/humble/), then:

```bash
conda create -n go1sim python=3.10
~/miniconda3/envs/go1sim/bin/pip install "numpy<2" mujoco==3.2.7 pyyaml
```

Setting `OMNI_KIT_ACCEPT_EULA=YES`, as the commands below do, means that you accept NVIDIA's Isaac Sim license terms.

## Training the policy

Run everything in this section and the next from `isaaclab_bf/`:

```bash
cd isaaclab_bf
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/miniconda3/envs/isaaclab/bin/python
```

### Train one policy

```bash
$PY -u train.py --task BF-Go1-TrotDR-BfPosVel-v0 --headless --seed 1 --max_iterations 2500
```

| | Vanilla | Angle barrier | Angle + velocity barriers |
|---|---|---|---|
| Simulation study | `BF-Go1-TrotNR-Vanilla-v0` | `BF-Go1-TrotNR-BfPos-v0` | `BF-Go1-TrotNR-BfPosVel-v0` |
| **For the real robot** | `BF-Go1-TrotDR-Vanilla-v0` | `BF-Go1-TrotDR-BfPos-v0` | `BF-Go1-TrotDR-BfPosVel-v0` |

Training uses 4096 parallel environments and takes about one hour per policy on an RTX 2080 Ti. Checkpoints go to
`logs/rsl_rl/bf_go1/<date>_<policy>_s<seed>/`; the final one is `model_2499.pt`. Follow the progress with:

```bash
$PY -m tensorboard.main --logdir logs/rsl_rl/bf_go1
```

The barrier strength can be changed from the command line, for example for the angle barrier:

```bash
$PY -u train.py --task BF-Go1-TrotNR-BfPos-v0 --headless --seed 1 --max_iterations 2500 \
    env.rewards.barrier_pos.params.A=0.05 env.rewards.barrier_pos.params.B=1.0
```

### Reproduce all results

```bash
./run_batch9.sh       # simulation study: 3 policies × 3 seeds, evaluation, figures, video (about 10 h)
./run_batch10.sh      # sim-to-real: 3 policies, evaluation, figures, video, policy export (about 5.5 h)
```

Both scripts train up to two policies at a time, which fits on an 11 GB GPU. They skip any policy whose final checkpoint
already exists, so to retrain one, first move its folder out of `logs/rsl_rl/bf_go1/`.

`run_vanilla5k.sh` continues vanilla to 5000 iterations for the longer-training comparison. It names one specific run folder
in its `SRC` line; change that line to your own vanilla run.

## Evaluation and simulation videos

### Everything at once

```bash
BF_BATCH=9 ./post_all9.sh 2500      # simulation study  -> results/
./post_all10.sh 2500                # sim-to-real       -> results_sim_to_real/
```

Evaluations whose output file already exists are skipped; delete that file to repeat one. **Figures, tables and videos are
always redrawn and overwrite the existing ones.**

### One policy, step by step

This example uses the sim-to-real policy with both barriers. The two `BF_*` variables select the sim-to-real policies and
their results folder; leave both unset for the simulation study.

```bash
export BF_BATCH=10 BF_RESULTS=$PWD/results_sim_to_real
CKPT=$(ls logs/rsl_rl/bf_go1/*_trotdrbfposvel_s1/model_2499.pt)
TASK=BF-Go1-TrotDR-BfPosVel

$PY -u rollout.py --task $TASK-v0      --checkpoint $CKPT --mode eval --dr off --headless   # metrics, nominal physics
$PY -u rollout.py --task $TASK-v0      --checkpoint $CKPT --mode eval --dr on  --headless   # metrics, randomized physics
$PY -u rollout.py --task $TASK-v0      --checkpoint $CKPT --mode sweep --headless           # tracking of fixed commands
$PY -u rollout.py --task $TASK-Play-v0 --checkpoint $CKPT --mode record --headless          # trajectory for the video
$PY -u diag_falls.py --task $TASK-v0   --checkpoint $CKPT --num_envs 4096 --headless        # falls in 4096 episodes
```

### Videos and figures

A video is made in two steps: `rollout.py --mode record` saves the trajectory simulated in Isaac Lab, and `make_video.py`
draws that trajectory with MuJoCo. MuJoCo only draws here; it does not simulate the motion. If the trajectories already exist,
no training or simulation is needed:

```bash
MJPY=~/miniconda3/envs/mjrender/bin/python
MUJOCO_GL=egl $MJPY make_video.py     # side-by-side video, one video per policy, Fig. 9 frames, command-tracking plot
$MJPY plot_fig10.py                   # Fig. 10: actions over time
$PY plot_fig8.py                      # Fig. 8: training curves
$PY summarize.py                      # eval_metrics.md and eval_metrics.csv
$PY analyze.py                        # analysis.md: posture, gait and energy by joint
```

- `make_video.py` needs about 2.5 GB of free memory. By default it picks each policy's best seed; choose another with, for
  example, `--trotnrvanilla trotnrvanilla_s2`.
- To keep the existing videos, add `--out_dir <folder>`. The per-policy videos are still written next to the trajectories.

To watch and drive a policy live instead, use the [MuJoCo stand-in](#2-test-in-simulation-first) below.

## Deploying on the real Go1

> **Warning: this controls the robot's motors directly, and a mistake can injure people or break the robot.** Hang the robot in
> a harness for the first runs, keep people clear, and keep the remote in your hand. **L2 or B is the emergency stop.** Use only
> the `trotdr*` policies: the `trotnr*` ones were trained without randomization and are not meant for hardware.

You need a Unitree Go1 **EDU**, its wireless remote, and a PC with ROS 2 Humble connected to the robot by Ethernet.

### 1. Build, and export a new policy if you have one

The three trained policies are already included, so you can go straight to the build:

```bash
cd go1_ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

To use a policy that you trained yourself, export and convert it first, then build again:

```bash
# in isaaclab_bf/, with PY, BF_BATCH, BF_RESULTS, CKPT and TASK set as in the evaluation section
$PY -u rollout.py --task $TASK-v0 --checkpoint $CKPT --mode export --dr off --headless
# in go1_ros2_ws/
~/miniconda3/envs/isaaclab/bin/python tools/export_policies.py
```

### 2. Test in simulation first

A MuJoCo stand-in replaces the robot and uses the same ROS 2 topics:

```bash
ros2 launch go1_policy sim.launch.py policy:=trotdrbfposvel_s1     # terminal 1: simulated robot with a viewer
ros2 run go1_policy keyboard_remote                                # terminal 2: r = stand/start/stop, w a s d j l = move, x = e-stop
tools/run_sim_test.sh trotdrbfposvel_s1                            # or: an automatic test with a PASS/FAIL report
```

### 3. Connect to the robot

```bash
tools/setup_network.sh eno1       # your wired interface; gives the PC the address 192.168.123.162
tools/setup_network.sh --check    # pings the robot's computers
```

Turn the robot on and wait until it stands. Then switch it to low-level mode with the remote: **L2+A**, **L2+A** again,
**L2+B**, then **L1+L2+START**. The robot goes limp, because its built-in controller is now off. A reboot restores normal mode.

### 4. Raise the risk one step at a time

Go to the next step only when the current one works.

```bash
# a) Listen only: the bridge cannot move the robot. Expect "LINK CHECK PASSED".
ros2 launch go1_bridge bridge.launch.py          # terminal 1; stop it before step b
ros2 run go1_policy monitor --check              # terminal 2

# b) Dry run: the policy runs, but the motors stay limp. Try every remote button.
ros2 launch go1_policy robot.launch.py policy:=trotdrbfposvel_s1

# c) In the harness, feet off the ground, motion allowed, low speed limits. Test the emergency stop here.
ros2 launch go1_policy robot.launch.py policy:=trotdrbfposvel_s1 allow_motion:=true max_vx:=0.3 max_vy:=0.2 max_wz:=0.5

# d) On the ground with the harness slack: the same command as c. Raise the limits only after it tracks low speeds well.
```

| Remote | Action |
|---|---|
| **L2 or B** | **Emergency stop (damping), at any time** |
| R2 | Stand up → start the policy → back to standing |
| A, while standing | Sit down |
| Left stick / right stick | Move forward, back and sideways / turn |
| Hold L1 | Stop walking and use the sticks for body pitch and height |

Each session is saved to `~/go1_logs/<time>_<policy>.npz`.

**What to check at each step**

- **a) Listen only:** about 500 packets per second, and joint readings inside their limits. Move each leg by hand and check that the
  reading of *that* joint changes in the right direction: hip + moves the foot to the robot's left, thigh + swings the foot backward,
  and a more negative calf means more bent. Press every remote button and move every stick, and check that the monitor shows it. Fix
  any wrong joint, sign or stick direction before going on.
- **b) Dry run:** R2 goes to standing, then to the policy, then back; L2 stops it. The status line (`ros2 topic echo
  /go1/policy/status`) should follow the sticks and show `late=0`.
- **c) In the harness:** press R2 to stand, then L2 once: the legs must go soft. Press R2 to stand up again.
- **d) On the ground:** start with zero command (it trots in place), then small stick movements.

**Automatic safety stops.** The bridge or the policy node switches the motors to damping when: L2 or B is pressed, no command arrives
for 0.1 s, the robot's state is older than 50 ms, the body tilts more than 0.8 rad (policy node) or 1.0 rad (bridge), a joint moves faster
than 40 rad/s, a command is not a finite number, or the SDK's power protection trips. Without `allow_motion:=true` the motors get zero
torque. After a stop, press R2 to stand up again.

**If something does not work**

- **The monitor shows no packets:** run `tools/setup_network.sh --check`, check that the robot is in low-level mode, and check that no
  other program uses UDP port 8090 (`ss -ulpn | grep 8090`).
- **Values look wrong, or the motors do not respond:** the SDK version must match the robot's firmware. This workspace uses v3.8.0; newer
  firmware may need a later v3.8.x in `go1_ros2_ws/third_party/unitree_legged_sdk`.
- **The robot walks the wrong way:** check the stick directions in the monitor, and set `vx_sign`, `vy_sign` or `wz_sign` in
  `go1_ros2_ws/src/go1_policy/config/policy.yaml`.

All three policies were run on a real Go1 on 2026-10-20, in short sessions of up to about 20 seconds, with the default limits of
0.5 m/s forward, 0.3 m/s sideways and 0.8 rad/s turning.

## Differences from the paper

- **Scope:** only the Go1 experiment is reproduced, not the CartPole, Half-Cheetah, Ant and Humanoid experiments.
- **Simulator:** Isaac Lab (Isaac Sim) instead of Isaac Gym.
- **Reward:** the paper's tracking terms use walk-these-ways' definitions, scales and multiplicative rule, plus its gait terms.
- **Barrier strength:** A = 0.05, B = 1 for the joint angles and A = 0.002, B = 0.2 for the joint velocities, tuned for this setup. The values in the authors' code did not improve this Go1 task.
- **Extra policy:** the version with an additional barrier on joint velocities. The paper tests barriers on joint angles only
  and names joint velocities as a direction for further work.
- **Comparison:** the main results compare policies after equal training (2500 iterations). The paper's Fig. 9 compares 2.5k
  iterations with 5k for vanilla; that comparison is in the `vanilla5k/` folders.

The numbers here therefore should not be read as a check of the paper's exact figures.

## Credits and licenses

This repository mixes work under different licenses, so no single license covers all of it.

### The original paper and method

- The method, the paper and its figures are the work of Nilaksh, Abhishek Ranjan, Shreenabh Agrawal, Aayush Jain, Pushpak Jagtap
  and Shishir Kolathaya (IIT Kharagpur and IISc Bangalore), who keep all their rights.
- `BF_Inspired_Reward_Shaping.pdf` is an unmodified copy of [arXiv:2403.01410v2](https://arxiv.org/abs/2403.01410v2), which the
  authors released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). You may share it with credit, for
  **non-commercial** purposes only, and adaptations must carry the same license.
- `BF_Inspired_Reward_Shaping_Summary.pdf` is a summary based on that paper. Share it only under the same CC BY-NC-SA 4.0 terms.
- The version published by IEEE is covered by IEEE's own terms and is not included here.

### The authors' code

The [authors' code](https://github.com/Safe-RL-IISc/barrier_shaping) is under the MIT License, Copyright (c) 2023 Nilaksh. Most of
the barrier code here was written from the paper's equations. These parts follow the authors' code: `barrier_exp_anymal` in
`bf_go1/mdp/rewards.py`, the constants A = 0.1269 and B = 11 in `bf_go1/env_cfg.py`, and the sign convention in
`bf_go1/mdp/barrier_math.py`.

### Third-party software

| Component | Where | License | Copyright |
|---|---|---|---|
| [walk-these-ways](https://github.com/Improbable-AI/walk-these-ways): reward rule, gait clock, gait rewards, randomization settings, re-implemented for Isaac Lab | `isaaclab_bf/bf_go1/` | MIT | (c) 2022 MIT Improbable AI Lab |
| [legged_gym](https://github.com/leggedrobotics/legged_gym), on which parts of walk-these-ways are based | `isaaclab_bf/bf_go1/` | BSD-3-Clause | (c) 2021 ETH Zurich, Nikita Rudin; (c) 2021 NVIDIA CORPORATION & AFFILIATES |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab): `train.py` (modified) and `cli_args.py` | `isaaclab_bf/` | BSD-3-Clause | (c) 2022-2026 The Isaac Lab Project Developers |
| Go1 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), unmodified | `isaaclab_bf/third_party/`, `go1_ros2_ws/src/go1_policy/sim/` | BSD-3-Clause | (c) 2016-2022 HangZhou YuShu Technology Co., Ltd. ("Unitree Robotics") |
| [unitree_legged_sdk](https://github.com/unitreerobotics/unitree_legged_sdk) v3.8.0, unmodified | `go1_ros2_ws/third_party/` | MPL-2.0 | Unitree Robotics |

The Go1 model and the Unitree SDK keep their own `LICENSE` files in their folders; leave them there. Isaac Sim, PyTorch, rsl-rl,
MuJoCo and ROS 2 are not included and have their own licenses. Isaac Sim is subject to NVIDIA's terms.

### Code written for this reproduction

The ROS 2 packages `go1_bridge`, `go1_policy` and `go1_msgs` are marked BSD-3-Clause in their `package.xml` files. No license has
been chosen yet for the rest of the original code in this repository, so please ask before reusing it.

"Unitree", "Go1", "NVIDIA" and "Isaac" are trademarks of their owners. This project is not affiliated with them.

### License texts

<details>
<summary>MIT License (barrier_shaping, walk-these-ways)</summary>

```
Copyright (c) 2023 Nilaksh
Copyright (c) 2022 MIT Improbable AI Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>

<details>
<summary>BSD 3-Clause License (Isaac Lab, legged_gym)</summary>

```
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
Copyright (c) 2021, ETH Zurich, Nikita Rudin
Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>

## Citation

If you use the method, please cite the original paper:

```bibtex
@inproceedings{nilaksh2024barrier,
  title     = {Barrier Functions Inspired Reward Shaping for Reinforcement Learning},
  author    = {Nilaksh and Ranjan, Abhishek and Agrawal, Shreenabh and Jain, Aayush and Jagtap, Pushpak and Kolathaya, Shishir},
  booktitle = {2024 IEEE International Conference on Robotics and Automation (ICRA)},
  pages     = {10807--10813},
  year      = {2024},
  doi       = {10.1109/ICRA57147.2024.10610391}
}
```

The gait terms, reward rule and domain randomization come from:

```bibtex
@inproceedings{margolis2022walktheseways,
  title     = {Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior},
  author    = {Margolis, Gabriel B. and Agrawal, Pulkit},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2022}
}
```
