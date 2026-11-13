# 身体生成适配接口与检查

本模块只调用官方函数，不实现新的 mutation、几何生成、随机种子或纹理修改。增量去重、数据库顺序、预算、信号和最终打包由父调度器负责。官方跟踪源码保持未修改。

## 调用

```python
from audit_incremental.generation import setup_worker, generate_one, inspect_existing
setup_worker('/home/vivian/Desktop/runyangl/loki/derl/webdataset/ft',
             population=500000, min_limbs=4, max_limbs=10, rng_seed=3429)
result = generate_one(index, '0-INDEX-incYYYYmmddHHMMSS')
```

建议每个进程池worker以`setup_worker`初始化。它在worker内切换到官方`derl`目录，合并原`configs/evo/ft.yml`，按请求配置OUT_DIR、limb范围和population。`cfg.RNG_SEED=3429`只是保留官方配置，不额外设置任何Python/NumPy/Torch RNG。官方函数内的随机行为保持原样，不宣称逐位可复现。

`generate_one`直接调用从`derl/tools/evolution.py`加载的`limb_count_pop_init(index, body_id)`；核查其函数来源。随后直接调用`derl.utils.similarity.geom_orientations_from_xml`，取得真实MuJoCo `sim.forward`的每个limb的9维`geom_xmat`，保留float64、不round、不归一化。

`inspect_existing(xml,pkl=None)`用于导入已有原始身体。默认PKL为同一ft目录下`unimal_init/<同ID>.pkl`。它验证同stem、PKL记录的源XML名称、limb数、motor数、orientation维数/有限性，并核查编译前后源字节hash没有改变。它不改XML、PKL、身体ID，也不执行动作或RL rollout。

## 结果字段

成功：`status='ok'`，包含`body_id,xml,pkl,xml_sha256,pkl_sha256,num_limbs,num_actuators,orientations,is_existing,source`。`orientations`是可JSON化的float64矩阵list，shape为`[num_limbs,9]`。

新生成另带`index,generation_seconds,generation_cpu_seconds,claim`。`source`记录实际官方函数文件及SHA256。错误：`status='error'`，包含`error_kind,error`与可获得的路径/traceback；不完整或读取中变化的输入标`retryable=True`。只有成功的真实paired+finite候选可以增加有效candidate计数；尝试数、失败、不完整、重复和接受数应分别统计。

## 原始数据保留与冲突

- 发现任一同ID XML/PKL已经存在，立即拒绝生成；不覆盖源文件。
- 每个新ID在`raw_root/.incremental_claims/ID.json`以独占创建方式认领，防止两个worker意外写同一ID。
- 失败、中断、缺文件、重复均不会由本模块删除任何XML/PKL；claim也保留。
- 已认领ID不能重复生成。恢复时先inspect完整未入库pair，缺失或不完整则保留原件并分配新ID。
- 本模块未安装SIGTERM处理器，也不向其他进程发送信号。父调度器必须只管理本次新job的pool/service，并持久化SQLite状态；任意强制终止可能留下partial文件，这些仍保留供恢复审计。

`iter_bounded(pool,candidates,max_pending)`提供按候选顺序返回的有界提交辅助器，不提前构造100万候选；父调度器可用`max_pending=workers*2`，也可自行实现等价的有界调度来配合stop检查和数据库事务。

## 已执行的检查

在独立Conda `loki`、CPU环境运行：

```bash
python -m unittest audit_incremental.test_generation -v
```

四项全部通过：

1. 已有官方身体的orientation与官方reader直接调用逐元素相同，XML/PKL原始字节未变。
2. incomplete pair保留，生成器拒绝覆盖其XML。
3. 错ID的XML/PKL配对被拒绝，源字节未变。
4. 在`test_outputs`独立位置使用官方函数真实生成一个身体，重复ID被拒绝，claim完成且两源文件未变。

2026-11-06本轮运行耗时10.780秒。所有probe/fixture产物保留在`audit_incremental/test_outputs/1794002158782715400/`；它们不计入正式candidate或accepted身体池。生成probe完整记录为该目录下`real_probe.json`。
