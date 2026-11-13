# 当前执行口径：先完整生成，筛选后定

用户最新指示为“先全跑了，后面再看怎么筛”。当前目标是收集500000组完整、兼容官方向量输入的原始候选，不再以500000个方向代表为停止条件。

每个完整候选均计数；方向相似、XML哈希相同或输入向量相同均不会导致筛除。XML/PKL配对、可读取性及官方pkl_to_vec/latent输入兼容性检查只是确保文件完整，错误原件保留并单列。生成仍调用未修改的官方每身体生成函数，没有增加新的seed或修改纹理。

此前的全部原始XML/PKL保留并继续使用，包括标记为duplicate的33755个候选。暂停方向筛选时已检查37763组，另有未提交的预取文件；这些预取文件也会重新核验接续。既有方向判重账本和4008个方向代表保留为历史结果，不能当作当前可用数据总数。

当前路径与进度：

- 原始数据：`derl/webdataset/ft/{xml,unimal_init,unimal_init_vec}/`。
- 新收集账本：`audit_incremental/collection_state/collection.sqlite3`。
- 实时数量：`run_logs/collection_progress.json`。
- 完整候选清单：收集完成后写 `audit_incremental/collection_state/collected_manifest.jsonl`。
- 收集完成标记：`audit_incremental/collection_state/collection_complete.json`，不代表筛选或运动性能验证完成。
- 按之前的打包要求，收齐后由官方打包脚本对独立暂存副本打包，全量未筛选归档放在 `/home/vivian/Desktop/runyangl/loki/webdataset.tar`。原始文件保留；全成员哈希核验后才写归档完成标记。

后台服务：`loki-collect-500k.service`。不设时间上限，保留32核CPU配额、64GiB内存上限和20GiB磁盘安全余量以保护旧任务。原来增量方向筛选服务已停止，不再追逐50万个方向互异代表。旧审计项目及其后台进程、环境和数据保持不变。

```bash
systemctl --user status loki-collect-500k --no-pager
cat /home/vivian/Desktop/runyangl/loki/run_logs/collection_progress.json
tail -f /home/vivian/Desktop/runyangl/loki/run_logs/collection.log
```

采集与筛选分开记录。这50万是待筛选的有效候选，不承诺500000个不同几何类别、不同运动模式或已经学会行走。
