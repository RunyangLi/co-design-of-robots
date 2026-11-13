# 从已完成50万安全扩到100万候选

本次扩容继承已经完成的50万候选，只补齐缺少的50万。收集阶段不做形态筛选；100万完成后，由单独的官方策略筛选步骤处理。官方生成函数、纹理和未额外设置RNG的行为均不变。

## 路径隔离

| 内容 | 路径 |
|---|---|
| 原始XML/PKL/PT，共享复用且保留 | `derl/webdataset/ft/{xml,unimal_init,unimal_init_vec}/` |
| 原50万账本及完成证明，保持原件 | `audit_incremental/collection_state/` |
| 新100万独立账本、manifest和完成证明 | `audit_incremental/collection_state_1m/` |
| 新收集进度 | `run_logs/collection_1m_progress.json` |
| 新账本的来源证明 | `audit_incremental/collection_state_1m/extension_seed.json` |

新控制器不会使用`derl/all_candidates`、`all_candidates`或已有tar的输出位置。原50万的打包可以继续运行；其staging hardlinks/mv不会移动此处的raw源路径。扩容步骤本身不打包、不发布默认`webdataset.tar`。

## 启动与恢复

只启动扩容收集：

```bash
cd /home/vivian/Desktop/runyangl/loki
bash audit_incremental/launch_collection_1m.sh
```

该脚本激活现有Conda `loki`，使用32 workers，调用：

```bash
python -m audit_incremental.extend_collection \
  --source-state audit_incremental/collection_state \
  --state-root audit_incremental/collection_state_1m \
  --target-candidates 1000000 --workers 32 \
  --progress-path run_logs/collection_1m_progress.json --run
```

再次执行同一入口会恢复新账本，不会重新复制或覆盖正在增长的数据库。若新100万已经完成，再次执行只返回原完成证明，不重写完成marker/manifest。

只准备账本、不启动身体生成，去掉`--run`。正式后台运行和service资源限制由主调度器设置；本脚本不会停止或向任何已有任务发送信号。

## 实际复用机制

1. 检查原50万完成证明和原manifest SHA256。
2. 以SQLite只读快照backup，把原约2GB账本写到独立新目录。身体文件只保留原绝对路径和hash引用，不复制或重新生成。
3. 校验数据库integrity与已有身体数量，记录来源完成证明及manifest哈希，把**新账本**目标设置为100万。
4. Collector继承全部50万个已收集ID，原XML/PKL/PT被识别为已完成，不再次投递给worker。任何之前完整但尚未入账的raw pair可单独采纳。
5. 从现存XML/PKL/claim和已调度计数中确定新ID起点，只生成缺额。队列不超过`workers*2`且不超过剩余缺口。
6. 完成100万时重新核查全部XML/PKL/PT哈希，生成新`collected_manifest.jsonl`及`collection_complete.json`。不创建冒充官方流程的`init_setup_done`。

完成state不可直接改变target；`collect.py`会拒绝这种调用，防止误把原50万manifest/marker覆盖成100万。扩容必须使用上述独立state入口。

## 后续筛选接口

主流程在独立筛选实现验证完成后，再执行：

```bash
python -m audit_incremental.official_filter \
  --collection-state audit_incremental/collection_state_1m \
  --state-root audit_incremental/official_1m_state \
  --target-selected 500000 --workers 32
```

此处只记录主调度接口，不表示筛选已经运行或完成。筛选/归档的实现与启动由主流程负责；筛选后的独立归档名计划为`webdataset_official_500k.tar`，现有未筛选归档保持保留。默认归档的发布另行处理。

## 已完成的隔离验证

测试位置：`audit_incremental/test_extension/1794217810872302963/`，结果`verification.json`。

- 建立2体完成collection，再准备独立4体目标；账本继承2体。
- 增加一个已有raw pair，先用`--no-generation`采纳后停在3体，未创建错误的完成证明。
- 恢复后只调用官方生成函数新增1体，最终4体完成。
- 原2体manifest/marker、所有既存XML/PKL/PT字节hash均未变。
- 直接在原完成state把target改成4会被拒绝。
- 对已完成扩容重复执行，不重写新完成marker。

这些测试使用独立raw/state/progress；没有启动、停止或改动任何生产服务、旧审计或已有归档。

## 限制与风险

- 新账本需额外约2GB备份空间，后续还需额外身体文件和数据库增长空间；全程保留至少20GiB磁盘余量，达到保留线时保存状态停止。
- 若首次SQLite备份中途被强制终止，`.seed.tmp`会保留，下一次会明确拒绝覆盖；需要检查该部分备份，或保留它并使用另一新state目录。已正式seed完成的扩容可直接恢复。
- 保留官方未实际设置生成RNG的行为，新增身体不是按3429逐位确定生成；文件与账本哈希用于本次结果追溯。
- 收集到100万只证明兼容输入数量完成，后续连通分量与padding筛选必须单独报告。此阶段没有训练或行为有效性结论。
