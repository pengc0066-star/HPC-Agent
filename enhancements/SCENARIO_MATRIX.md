# 场景矩阵

| 场景 | 注入方式 | 期望 recovery_reason | 期望状态 | 当前支持 |
| --- | --- | --- | --- | --- |
| happy_path | 正常提交并输出预期结果 | none | FINISHED | 已支持 |
| missing_module | `import definitely_missing_pkg` | python_dependency | ENV_PREP | 已支持 |
| python_runtime | `raise ValueError("boom")` | python_runtime | WRITE_PYTHON | 已支持 |
| invalid_partition | 不存在的 `#SBATCH --partition` | partition_or_qos | WRITE_SLURM | 已支持 |
| dcu_gres_required | DCU 分区/QOS 拒绝 `gres/dcu request 0` | dcu_gres_required | WRITE_SLURM | 已支持，强制保留 `#SBATCH --gres=dcu:1` |
| mpi_runtime | 错误 module 或 `libmpi.so` 缺失 | mpi_runtime | WRITE_SLURM | 已支持 |
| oom | 低内存 + 大对象分配 | out_of_memory | WRITE_SLURM | 已支持 |
| timeout | 极短 `--time` + sleep | timeout | WRITE_SLURM | 已支持 |
| preempted/node_fail | 调度器抢占或节点失败 | transient_scheduler_failure | SUBMITTING | 已支持 |
| cancelled_by_user | 人工 cancel | cancelled_by_user | FINISHED | 已支持，自动恢复跳过 |
| stale_monitor | `--async` 后杀掉 monitor pid | none | 原任务继续监控 | 已支持 |
| verify_file | `--verify-mode file_exists` | verification_failed 或 none | WRITE_PYTHON/FINISHED | 已支持 |
| verify_stdout | `--verify-mode stdout_contains` | verification_failed 或 none | WRITE_PYTHON/FINISHED | 已支持 |

## 简历可用口径

真实测试跑完后，如果 8 个核心场景都通过，可以写：

> 构建真实集群故障回放矩阵，覆盖依赖缺失、Python 运行时异常、分区/QOS、MPI 环境、OOM、TIMEOUT、后台监控失效接管等场景，并将恢复结果归档到 checkpoint 与 runs 目录，提升长任务执行链路的可验证性。

如果还没跑完真实测试，只写当前代码能力：

> 实现对分区/QOS、DCU GRES 资源声明缺失、MPI 环境、依赖缺失、OOM、TIMEOUT 等错误的结构化分类与阶段回退，并通过单元测试覆盖状态机、故障恢复、后台监控和结果归档。
