<h1 align="center">PRIME</h1>

<p align="center"><b>Scaling Robotic Problem Solving Agents through RL in Programmable Physical Worlds</b></p>

<p align="center">
  <a href="assets/paper.pdf">Paper</a> ·
  <a href="https://umass-embodied-agi.github.io/PRIME/">Project page</a> ·
  <a href="https://umass-embodied-agi.github.io/PRIME/#real">Robot demos</a> ·
  <a href="https://huggingface.co/zhouqh/PRIME-27B">Model</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

<a href="https://umass-embodied-agi.github.io/PRIME/#formula"><img src="assets/teaser.png" alt="PRIME"></a>

This repository contains inference code for **PRIME**, a 27B vision-language model that writes and runs Python to control a robot using RGB-D observations.

## Quick start

Run one simulated billiards episode from the repository root. Use Linux x86-64,
Python 3.12, Bash, Git, curl, util-linux, NVIDIA EGL and an NVIDIA GPU with
sufficient memory for the 27B BF16 model, its KV cache and the planner.
The weights alone take about 54 GB. The full memory requirement depends on
context length and concurrency. The launch scripts expect paths without spaces.

The agent executes generated Python in a separate process. Its worker requires
Landlock and seccomp. Run in a disposable, unprivileged environment without
secrets or sensitive mounts. Use trusted checkpoints because the launchers
enable remote model code.

In a fresh environment, install CUDA-enabled PyTorch and vLLM (tested with
vLLM 0.29.0), then install the harness and download the model.

```bash
python -m pip install -r requirements-agent-runtime.txt -r requirements-planner.txt
python -m pip install huggingface_hub
export HARNESS_PYTHON="$(command -v python)"
export MODEL="$PWD/models/PRIME-27B"
hf download zhouqh/PRIME-27B --local-dir "$MODEL"

export OUT="$PWD/outputs/billiards-smoke"
BILLIARDS_EPISODE=BL21_s0 bash scripts/billiards/eval.sh
cat "$OUT/runs/BL21_s0/summary.json"
```

Check the summary for the episode status and success flag. The episode log is
in the same directory. Service logs are under `$OUT/logs`. For the full run,
use `OUT="$PWD/outputs/billiards" bash scripts/billiards/eval.sh`. Use a
separate output directory for each model and configuration. Reusing the
directory resumes a run. The launchers use local model weights in offline mode.

## Additional simulator setup

The benchmark launchers run under Bash or Slurm. Set the variables listed in
each script header. The Isaac Sim launchers use a second visible GPU for the
simulator when available. Review NVIDIA's license and privacy settings before
installing or launching Isaac Sim. Configure your choices in your environment.
The scripts inherit them without setting consent on your behalf.

- **LIBERO**: `WORK_DIR="$PWD/outputs/libero-work" bash scripts/benchmarks/install_libero_env.sh` creates `envs/libero` and `envs/mesa` under `WORK_DIR`. Use a fresh work directory with uv, micromamba and Git.
- **RoboLab**: a checkout of [RoboLab](https://github.com/NVlabs/RoboLab) (tested at v0.3.3, `dc33838`) and its Isaac Sim 6.0.1 environment, installed following RoboLab's instructions (`ROBOLAB_ROOT`, `ROBOLAB_ENV`).
- **RoboDojo**: a checkout of [RoboDojo](https://github.com/robodojo-benchmark/RoboDojo) with the [Isaac Sim 6.1 patches](integrations/robodojo/isaac61/README.md) and RoboDojo's assets in `Assets/` (see RoboDojo's documentation for downloading them):

  ```bash
  export PRIME_ROOT="$PWD"
  export ROBODOJO_ROOT="$PWD/outputs/RoboDojo"
  git clone https://github.com/robodojo-benchmark/RoboDojo.git "$ROBODOJO_ROOT"
  cd "$ROBODOJO_ROOT"
  git checkout c3af1ac
  git am "$PRIME_ROOT"/integrations/robodojo/isaac61/patches/*.patch
  git submodule update --init
  git -C XPolicyLab checkout 4e5aee2
  git -C third_party/curobo checkout 895c651
  git -C third_party/IsaacLab remote set-url origin https://github.com/isaac-sim/IsaacLab.git
  git -C third_party/IsaacLab fetch origin
  git -C third_party/IsaacLab checkout ae37b02
  cd "$PRIME_ROOT"
  ```

  Then build its environment and link this repository's RoboDojo policy into the checkout:

  ```bash
  ROBODOJO_ENV="$PWD/outputs/robodojo-env" BUILD_CUDA=/usr/local/cuda-12.8 UV="$(command -v uv)" \
    STEPS="lab robodojo curobo link" bash integrations/robodojo/isaac61/install_env61.sh
  ```

## Documentation

Start with `run_episode()` (`agent_runtime/cli.py`) for episode setup and `Runner.run()` (`agent_runtime/runner.py`) for the multi-turn inference loop.

Each launch script lists its required environment variables.

| Evaluation | Launch script | Configuration |
|---|---|---|
| LIBERO | `scripts/benchmarks/eval_benchmark.sbatch` | `configs/eval/libero.json` |
| RoboLab | `integrations/robolab/sweep60.sbatch` | `configs/eval/robolab.json` |
| RoboDojo | `integrations/robodojo/sweep61.sbatch` | `configs/eval/robodojo.json` |
| Billiards | `scripts/billiards/eval.sh` | `configs/eval/billiards.json` |

File paths are relative to the repository root.

## License

Original PRIME code is available under the [Apache License 2.0](LICENSE).
Third-party assets, patches and model weights have separate terms.
See the [Panda source notes](sim_envs/assets/panda/SOURCE), the
[pool table attribution](sim_envs/assets/sketchfab_pool_table_mark_peters/LICENSE)
and the MIT notice in [measurement.py](agent_runtime/measurement.py).

## Citation

```bibtex
@misc{prime2026,
  title  = {Scaling Robotic Problem Solving Agents through {RL}
            in Programmable Physical Worlds},
  author = {Qiu, Xiaowen and Zhou, Qinhong and Hu, Diyi and
            Jiang, Keyue and Yang, Zeyuan and Yang, Yuncong and
            Chen, Jiaben and Zhang, Hongxin and Lin, Chunru and
            Sathe, Aneesh and Wang, Yian and Chen, Sunli and
            Held, David and Wu, Jiajun and Griffiths, Thomas L. and
            Choi, Yejin and Matusik, Wojciech and Tenenbaum, Joshua B. and
            Zeng, Hanqing and Gan, Chuang},
  year   = {2026},
  url    = {https://umass-embodied-agi.github.io/PRIME/}
}
```
