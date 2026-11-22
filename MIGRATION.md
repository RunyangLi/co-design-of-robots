# 在另一台服务器使用这份 Loki

> 新增的 Sol 多 GPU 入口和自动环境安装见 [`SERVER_SETUP.md`](SERVER_SETUP.md)。下面的单簇命令需要显式传入 `--cluster-tar-dir`。

本仓库保存代码和第 **191 epoch** 的 VAE；较大的数据与实验产物放在 GitHub Release **`loki-epoch191-migration-v1`**，通过下载脚本恢复。迁移包排除 `step_records` 和 `data_cache`，保留其余迁移清单内的数据、权重和结果。

目前已完成：50 万条数据的 VAE、全部 **40 簇**的聚类与诊断，以及 **第 0 簇**的一次完整机器人演化。第 0 簇完成 1,220 次 PPO 更新、99,942,400 个训练步。其余簇的演化没有全部完成；4,000 项未见任务评估和 40 项策略微调后来被用户取消。下载这些文件不代表已经完成那些评估，也不代表已经复现论文全部结果。

## 1. 克隆私有仓库，下载数据

先在新服务器安装 Git、GitHub CLI、Python 3.8 或更新版本及 `zstd` 命令，并使用有权访问该私有仓库的 GitHub 账号登录：

```bash
gh auth login
gh repo clone RunyangLi/co-design-of-robots
cd co-design-of-robots
python scripts/download_migration_assets.py --extract
```

附件合计约 7.9 GB。下载脚本会从上述 Release 获取迁移附件、校验并解包；建议预留至少 100 GB 可用磁盘空间，并确保文件系统能容纳数百万个小文件及硬链接。不要只下载 GitHub 的源码 ZIP，它不包含 Release 附件。

恢复后的主要位置如下，路径均相对仓库根目录：

| 内容 | 位置 | 用途 |
| --- | --- | --- |
| 第191 epoch VAE | `pretrained/vae_epoch191/` | 三份 `.pt` 权重与 `source_evidence.json`，随 Git 代码提供 |
| 原始50万条训练数据 | `official_1m_selected_500k.tar` | 重训 VAE 或重新做聚类；10,344,529,920 字节 |
| 全部40簇机器人数据 | `reproduction/runs/epoch191_20261113/clustering/cluster_tars/latent_cluster40_0.tar` 至 `latent_cluster40_39.tar` | 直接开始对应簇的机器人演化；合计10,344,734,720字节 |
| 聚类数组与诊断 | `reproduction/runs/epoch191_20261113/clustering/` | latent、标签、中心、样本键、图和校验出处 |
| 第0簇最终策略及训练结果 | `reproduction/runs/epoch191_20261113/evolution/cluster_00/` | `Unimal-v0.pt`、`config.yaml`、结果 JSON、最终机器人池与训练 sidecar |
| 第0簇前三名机器人 | `reproduction/runs/epoch191_20261113/single_cluster_00/top_agents/` | XML 与 PKL；排名见同级 `summary.json` |
| 当次报告 | `reproduction/runs/epoch191_20261113/report.html`、`report.pdf` | 查看当次实验与限制 |

`model.pt` 已包含完整 VAE，包括编码器、后验与解码器；`encoder.pt` 和 `decoder.pt` 是独立导出的组件。直接演化只需完整 `model.pt` 和对应簇的 tar，不需要重新训练 VAE，也不需要重新聚类。原始50万条数据并非50万种独立形态：它来自官方筛选流程的10,950个连通分量代表，并补齐到50万条；出处与限制保留在证据和报告中。

VAE `model.pt` 的 SHA-256 应为：

```text
60b2455b5a0c1ee9ccfbfa0ae95db413d7f52600e5ddc4af4382cf8a2fc622cb
```

原始 `official_1m_selected_500k.tar` 的 SHA-256 应为：

```text
37d81c649d09b8d793fe1511f017a45e27060aaa3156e7892e3f04fb63242a4d
```

## 2. 在新机器准备运行环境

**ASU Sol 请使用 [SERVER_SETUP.md](SERVER_SETUP.md) 中的集群 Mamba 和 `sbatch submit_setup.sh`，安装也需要 CPU 计算节点。以下 Conda 命令是其他服务器的通用示例。**

推荐使用 `migration/environment.lock.yaml`，它记录当前训练环境的包版本，并给 PyTorch CUDA 12.4 包配置下载索引。这是**包版本快照，尚未在新服务器验证**；根目录的 `environment.yaml` 保留原项目较宽泛的依赖声明。

需要在新服务器自行准备兼容的 Linux、NVIDIA 驱动、**MuJoCo 2.1 (`mujoco210`)**、编译器及无显示器渲染用的 OSMesa/OpenGL 系统库。Python环境包含 `mujoco-py`、`cython<3` 和 PyTorch/CUDA 依赖，但原生库不会随代码或权重自动安装；现代 `mujoco` Python 包也不能替代源码使用的 `mujoco_py` 接口。

先安装原生依赖，再将 MuJoCo 与 OSMesa 的真实位置加入环境，然后创建 conda 环境。例：

```bash
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"
export MUJOCO_PY_FORCE_CPU=1
export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
conda env create -f migration/environment.lock.yaml
conda activate loki
export PYTHONPATH="$PWD:$PWD/metamorph:$PWD/derl${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch, mujoco_py; print(torch.__version__); print(torch.cuda.is_available()); print(mujoco_py.__version__)'
```

原训练环境使用 Python 3.8、PyTorch `2.4.1+cu124`。新机器的 Conda 求解结果、编译器和 GPU 驱动可能不同，需按实际情况调整。示例中的 `/usr/lib/x86_64-linux-gnu` 只适用于相应 Linux 安装；若 OSMesa 安装在别处，请改为实际库目录。安装或首次导入 `mujoco_py` 时可能编译扩展，需先解决它报告的系统依赖问题。新启动脚本会设置项目导入路径和单线程 BLAS，但不自动安装原生依赖，也不保证任意服务器解包后即可开始训练。

可单独确认 VAE 权重可在 CPU 加载；此命令不会启动训练：

```bash
python - <<'PY'
import torch
from vae.model import Model_VAE
model = Model_VAE(4, 11, 14, 32, 32, n_head=4, factor=8)
weights = torch.load('pretrained/vae_epoch191/model.pt', map_location='cpu', weights_only=True)
model.load_state_dict(weights, strict=True)
model.eval()
print('epoch191 VAE loaded:', len(weights), 'tensors')
PY
```

## 3. 用191 epoch VAE开始一个新簇实验

从仓库根目录运行。先检查命令，再显式选择新服务器要使用的物理 GPU：

```bash
bash scripts/train_epoch191_cluster.sh --help
CUDA_VISIBLE_DEVICES=0 bash scripts/train_epoch191_cluster.sh 0 \
  --cluster-tar-dir "$PWD/reproduction/runs/epoch191_20261113/clustering/cluster_tars" --dry-run
CUDA_VISIBLE_DEVICES=0 bash scripts/train_epoch191_cluster.sh 0 \
  --cluster-tar-dir "$PWD/reproduction/runs/epoch191_20261113/clustering/cluster_tars"
```

`CUDA_VISIBLE_DEVICES=0` 是新机器上的示例选择；请按实际情况修改。源码中的 `DEVICE cuda:0` 指所选可见设备中的第一个逻辑 GPU。脚本保留用户给定的 `CUDA_VISIBLE_DEVICES`，不会固定使用旧机器的 GPU1。

默认使用当前 PATH 中的 `python`；也可以指定环境解释器和一个新的输出目录：

```bash
LOKI_PYTHON=/path/to/conda/envs/loki/bin/python \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/train_epoch191_cluster.sh 1 \
  --cluster-tar-dir "$PWD/reproduction/runs/epoch191_20261113/clustering/cluster_tars" \
  --output-dir "$PWD/metamorph/output/my_new_server/cluster01" \
  --seed 3429
```

默认输出为 `metamorph/output/epoch191_server/clusterXX`。脚本前台运行一个新实验，拒绝非空输出目录和历史 `reproduction/runs/epoch191_20261113/` 内的输出位置。`--dry-run` 只打印命令，不导入训练模块、不创建输出文件；没有下载数据时也会指出缺失文件。该脚本不自动接管历史进程或从历史 checkpoint 续跑。

新实验沿用当次正式计划的关键参数：20个机器人、40簇中选择一个簇、每2轮替换2个机器人、预热2轮、128个候选、seed3429；PPO使用32环境、每轮2,560步、8个优化epoch、batch5,120、名义预算100,000,000步。整轮取整后是1,220次更新、99,942,400步。默认只运行指定簇，不会自动发起40簇、评估或微调。

如需重做聚类，使用新的输出目录，显式指向本次迁移权重与原始 tar：

```bash
CUDA_VISIBLE_DEVICES=0 python -m reproduction.cluster_epoch191 \
  --checkpoint "$PWD/pretrained/vae_epoch191/model.pt" \
  --data-tar "$PWD/official_1m_selected_500k.tar" \
  --out-dir "$PWD/output/new_clustering_epoch191" \
  --seed 0 --n-clusters 40 --batch-size 4096 --device cuda:0
```

## 4. 历史记录与续跑边界

历史 `protocol.json`、`plans/`、systemd service、部分配置和 checkpoint 内保留原机器的绝对路径；它们用于审计，不应在新机器直接启动。`reproduction/downstream.py` 也仍包含原环境解释器路径。新启动脚本绕开这些机器特定的控制器设置，直接调用当前代码，并为权重、簇数据和新输出目录传入新机器路径。原始 `scripts/train_loki.sh` 中的模型目录是另一份200 epoch命名，使用本迁移包时应改用本页的191启动脚本。

`execution_scope.json` 记录后来改为只训练簇0；最终完成情况以 `single_cluster_00/summary.json` 和 `pipeline_state.json` 为准。旧 `downstream_summary.json` 可能早于最终单簇导出，不能据此认定正式结果不存在，也不能将其中未完成分支视为完成。

旧 checkpoint 不等于可无损恢复的全部运行状态：部分早期训练 sidecar 缺失奖励归一化等内存状态，路径也需要迁移。需要继续某个历史训练时，应先逐项核对其模型、优化器、归一化状态、配置和对应机器人池；本页提供的启动脚本专用于新实验。

历史 run 的 `performance_options.json` 是旧机器上经过特定 PyTorch 版本证明的可选优化设置。新脚本的默认输出目录不继承它；无需为加载 VAE 或开始新实验启用该优化。单簇结果的机器人排名使用训练奖励，未进行独立未见任务评估。
