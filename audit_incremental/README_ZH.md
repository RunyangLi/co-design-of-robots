# 当前任务：增量获得50万组非重复身体

本次修改由用户明确要求：先检查50万个有效候选的重复情况，之后边生成边检查，接收够50万个不同身体即停止，不预先生成100万个。为分散检查开销，从已有候选开始建立索引；在累计检查到50万个有效候选时保存首次统计。

重复规则保持官方 `geom_orientation`：肢体数相同，9维方向矩阵的 Hungarian 匹配距离和严格小于0.2即重复。每个候选与已接收身体比较，只接收不与任何已接收者重复的身体；不做原版连通分量合并，也不回填重复样本。这里的非重复只针对这一官方判据，不代表完整几何或物理参数相同与否。该变更不承诺得到原版批量流程相同的集合。

生成仍直接调用官方 `limb_count_pop_init` / `SymmetricUnimal`；方向矩阵仍由官方MuJoCo reader提取，实际判重仍调用原始 `is_same_morphology`。新代码只改变候选调度、比较索引和停止条件。保守距离下界索引不会替代最终官方比较；真实穷举对照和边界测试见本目录测试结果。官方跟踪源文件没有修改。

切换前原流程冻结时有16,244对XML/PKL，全部留在 `derl/webdataset/ft/`。逐一核验后导入；无效或中断文件原件也保留并单列错误。新生成原件继续写入该目录，ID不覆盖已有文件。接收样本另存 `unique_dataset/`，使用SQLite账本准确计数，重复原件也保留。

状态与成果：

- `audit_incremental/state/ledger.sqlite3`：所有候选、重复见证及接收记录。
- `run_logs/incremental_progress.json`：实时已检查、已接收、重复和错误数量。
- `audit_incremental/state/first_500k_check.json`：首次检查完50万个有效候选的统计。
- `audit_incremental/state/uniqueness_certificate.json`：最终50万个身体从XML独立重提取并复核的证书。
- `audit_incremental/state/archive_id_mapping.jsonl`：原始身体ID与归档整数ID的对应关系。
- `/home/vivian/Desktop/runyangl/loki/webdataset.tar`：最终归档，只有达到目标并通过证书和文件哈希核验才记为完成。

最终仍调用官方打包脚本，对接收集的独立暂存副本打包；原始候选与稳定ID副本不会被其 `mv` 删除。tar成员数量、配对和每个成员内容哈希都需核验。独立环境 `loki` 不与本任务删除/停止绑定。

后台服务 `loki-unique-500k.service`，无时间上限；保留32核CPU配额、64GiB内存上限和20GiB剩余磁盘安全线，以保护旧审计任务。没有以耗时为由扩大/降低唯一性目标。是否能达到50万取决于实际可生成的非重复形态数量，当前没有证明必然可达；未达到时只如实报告已有数量。

```bash
systemctl --user status loki-unique-500k --no-pager
tail -f /home/vivian/Desktop/runyangl/loki/run_logs/requested_commands.log
cat /home/vivian/Desktop/runyangl/loki/run_logs/incremental_progress.json
```

恢复时重新启动同一服务即可从SQLite和已有原件继续；不会重新丢弃或覆盖已收录身体。旧项目 `co_design_clustering/loki_cluster_behavior_audit` 的后台实验、规则、环境和数据均不在本次变更范围内。
