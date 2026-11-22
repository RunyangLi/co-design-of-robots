# Sol 服务器：环境安装与多 GPU 运行

这组脚本自动安装用户目录环境，支持多卡 VAE 特征提取，以及将不同机器人簇分配到不同 GPU 进行强化学习。集群账号权限、驱动、网络和可用资源仍由服务器决定。代码不会自行申请算力。

本次交付仅做语法、接口和命令预览检查；没有在 Sol 安装环境、提交作业或运行 GPU / MuJoCo 测试，不提供未经测量的加速比。

## 1. 更新代码和设置工作区

在服务器的项目根目录操作，例如 `~/co-design-of-robots-main`。如果是 Git 克隆，使用 `git pull` 更新；如果是源码 ZIP，请下载最新代码并更新代码文件，保留已下载的数据。

```bash
cd ~/co-design-of-robots-main
export LOKI_WORK_DIR="/scratch/$USER/loki"
```

工作区可以改成其他实际可写的共享或 scratch 路径。默认环境、下载缓存和新实验输出都使用工作区，历史数据和报告保留。scratch 的保留政策以集群规定为准，长期结果需要自行归档。

确认原始数据和权重已经存在：

```text
pretrained/vae_epoch191/model.pt
official_1m_selected_500k.tar
```

如果只缺原始训练 tar，可以单独下载、校验并解压这一附件，无需重复恢复全部历史小文件：

```bash
python3 scripts/download_migration_assets.py \
  --only webdataset_official_500k.tar.gz --extract
```

## 2. 使用集群 Mamba 安装环境（只申请 CPU）

Sol 官方提供的是 Mamba 模块。加载和查看版本本身不需要 GPU：

```bash
module load mamba/latest
mamba --version
```

ASU 要求包安装也在计算节点上执行，不能在 `sol-login01` 直接运行安装器。先预览，再提交 CPU 安装作业：

```bash
bash submit_setup.sh --dry-run
sbatch submit_setup.sh
```

`submit_setup.sh` 默认申请 `htc/public`、4 个 CPU、16G 内存、4 小时，不申请 GPU。它会加载 `mamba/latest`，调用安装器，并使用官方要求的 `source activate <环境路径>`。无需自行安装 Conda、Miniforge 或运行 `conda init`。环境安装成功后再提交聚类。

安装脚本支持 `--mamba-exe` 指定 Mamba 可执行文件、`--prefix` 指定私有 Python 环境、`--native-dir` 指定原生库位置，以及 `--env-file` 指定生成的环境文件。例如：

```bash
sbatch submit_setup.sh --prefix "$LOKI_WORK_DIR/envs/custom_loki"
```

自定义环境前缀时，后续提交前设置对应的 `LOKI_ENV_FILE`。安装器也可在已经分配的 CPU 作业内直接运行。旧的 `--conda-exe` 和 `--bootstrap-conda` 选项不再使用。其他选项见：

```bash
bash scripts/setup_server_env.sh --help
```

默认 Python 环境为 `$LOKI_WORK_DIR/envs/loki`，默认生成的激活文件为该环境内的 `etc/loki/env.sh`。安装后可这样加载：

```bash
source scripts/activate_loki_env.sh \
  --env-file "$LOKI_WORK_DIR/envs/loki/etc/loki/env.sh"
```

环境脚本会加载 Mamba 模块并用 `source activate` 激活私有环境，然后配置 `LOKI_PYTHON`、MuJoCo 和动态库路径，并保留调度器分配的 GPU 可见性。`MUJOCO_PY_FORCE_CPU=1` 选择 CPU/OSMesa 仿真扩展，不会把 PPO 策略计算改到 CPU。Slurm 提交脚本会自动查找上述默认环境文件。使用自定义环境文件时，先导出：

```bash
export LOKI_ENV_FILE=/absolute/path/to/env.sh
```

也可以复用已有完整环境，显式设置 `LOKI_PYTHON=/absolute/path/to/python` 并提供其原生库环境变量。安装器不会执行 MuJoCo 仿真；`mujoco_py` 的首次导入可能在之后的计算节点任务内编译扩展。

## 3. 双卡重新聚类

无需算力的预览：

```bash
bash submit_cluster.sh --help
LOKI_NUM_GPUS=2 bash submit_cluster.sh --dry-run
```

真正提交任务时运行：

```bash
sbatch submit_cluster.sh
```

默认申请一个节点、两张不限型号的 GPU、32 个 CPU、128G 内存、2 小时。分区与 QoS 默认 `public`。2 小时是作业时间上限；本地上次 50 万样本、40 簇的特征提取、KMeans 和分包校验三个阶段合计约 12.5 分钟，Sol 上暂估 15–60 分钟（不含排队），实际受节点 CPU 和存储速度影响。这些是可修改的请求，不保证当前账号一定能匹配节点；如需调整，直接使用 `sbatch` 参数覆盖脚本头：

```bash
sbatch --gres=gpu:4 --cpus-per-task=32 submit_cluster.sh
```

GPU 数量默认根据 Slurm 的可见设备推导，也可用 `LOKI_NUM_GPUS` 选择其中一部分。脚本不会提交更多任务，不会把调度器分配的设备替换成固定物理卡号。

数据和输出路径可以显式设置：

```bash
export LOKI_DATA_TAR=/absolute/path/to/official_1m_selected_500k.tar
export LOKI_CLUSTER_OUT_DIR="$LOKI_WORK_DIR/runs/my_epoch191_clustering"
sbatch submit_cluster.sh
```

默认输出为 `$LOKI_WORK_DIR/runs/cluster_<jobid>/clustering`；后续强化学习使用其中的 `cluster_tars/`。

多卡实现只由主进程顺序读取一次原始 tar，将不同 batch 交给不同 GPU 的常驻模型。GPU 进程使用 `spawn`，仅交换 CPU 数据；队列有上限，返回结果按原始行号写入。`--batch-size` 是每个 GPU worker 的 batch 大小。父进程和 worker 的 CPU 线程预算合计不超过指定 CPU 数，GPU 数为 N 时至少需要 N+1 个 CPU 线程。

单卡保留原来的特征提取路径。多卡保留完整 VAE forward 后第二次后验采样，但各卡采用独立、固定分配的随机数流，因此不承诺与单卡逐位一致。GPU 数量、批大小和随机策略写入 provenance，改变这些设置时应使用新的聚类输出目录。

KMeans 仍使用 CPU 的完整 Lloyd 算法：40 簇、10 次初始化、最大300轮、tol=1e-4。其阶段不会自动用满 GPU。完成后 `embedding_workers.json` 记录各 GPU worker 的 PID、样本数、batch 数和耗时；实际性能需要之后在分配的计算节点上测量。

## 4. 按簇并行强化学习

必须显式选择新聚类输出。例如：

```bash
export LOKI_CLUSTER_TAR_DIR="$LOKI_WORK_DIR/runs/my_epoch191_clustering/cluster_tars"
export LOKI_RL_OUT_DIR="$LOKI_WORK_DIR/runs/evolution_epoch191"
export LOKI_CLUSTERS=0-1
bash submit_rl.sh --dry-run
```

上面只打印命令。准备好训练时，使用同样的变量提交：

```bash
sbatch submit_rl.sh
```

默认每张 GPU 同时训练一个独立簇。设置 `LOKI_CLUSTERS=0-39` 可以排队训练40簇；设置 `LOKI_SEEDS=3429` 选择种子。每个策略的模型、优化器、归一化、检查点和日志独立，各簇之间不平均梯度。`LOKI_PER_GPU` 控制每张卡的并发数，默认1；未测量显存和 CPU 压力前保持默认值。

每簇沿用正式演化预算：20个机器人、32个环境、每次2560步、PPO优化8轮、batch5120、名义1亿步，整轮为1220次更新和99,942,400个训练步。24小时是单次作业上限，不代表全部任务会在一天完成。

日志和状态位于 `LOKI_RL_OUT_DIR` 内：

- `logs/`：各簇的训练日志。
- `job_status/`：各簇的运行和完成状态。
- `parallel_rl_manifest.json`：输入校验和与配置。
- `parallel_rl_status.json`：队列状态。
- `seed_3429/cluster_00/` 等目录：策略和续跑检查点。

需要继续同一轮训练时，保持 `LOKI_RL_OUT_DIR`、簇列表、种子和输入目录相同，再次提交 `submit_rl.sh`。默认 `--resume-state auto` 会恢复未完成任务，并校验完成标记。新检查点只保存当前策略所在设备的 CUDA 随机状态，支持策略移动到另一张逻辑 GPU；MuJoCo 仿真 episode 仍从 reset 开始，不是逐步重放。

这些入口不会启动未见任务评估或策略微调，也不会接管历史运行记录中的旧 PID、systemd service 或旧机器的绝对路径配置。

## 5. 已完成与待验证

本次仅执行 Python 编译/AST、Shell 语法、CLI help 和 dry-run 检查，没有申请或使用 GPU，没有运行数据集聚类、训练、MuJoCo reset/step、环境安装或首次扩展编译。

仍需在目标服务器实际确认：Mamba 依赖求解与下载、原生库加载和首次编译、Slurm 资源匹配、多卡实际吞吐、仿真运行及长期 checkpoint 续跑。安装或计算节点报告的错误应保留日志定位，不能根据静态检查宣称这些已经通过。

参考：[ASU Mamba 环境](https://docs.rc.asu.edu/mamba/)、[ASU 安装要求](https://docs.rc.asu.edu/python-common-issues/)、[Sol 资源申请](https://docs.rc.asu.edu/requesting-resources/)、[MuJoCo 2.1.0](https://github.com/google-deepmind/mujoco/releases/tag/2.1.0)、[mujoco-py](https://github.com/openai/mujoco-py)。
