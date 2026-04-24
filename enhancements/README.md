# HPC-Agent 补强说明

这个目录用于沉淀 HPC-Agent 的补强路线、真实集群测试方法和实验记录模板。

当前已经落地到主代码的增强：

- 增强故障分类：新增 OOM、TIMEOUT、PREEMPTED/NODE_FAIL、用户取消等恢复分支。
- 增加结果校验器：支持 `file_exists`、`stdout_contains`、`json_key`、`regex` 四种校验模式。
- 增加 CLI 校验参数：可以在真实集群测试时直接传入 `--verify-mode`、`--verify-target`、`--verify-value`。
- 增加单元测试：覆盖新增故障分类与结果校验逻辑。

建议接下来优先跑真实测试，按 `REAL_TEST_RUNBOOK.md` 记录结果。

## 快速命令

单元测试：

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

带结果校验的真实任务示例：

```powershell
python main.py --config config.yaml --checkpoint session-happy.json --verify-mode stdout_contains --verify-value "500500" "Write a Python Slurm job to compute sum from 1 to 1000 and print 500500"
```

准备并执行一个故障场景：

```powershell
python enhancements\tools\prepare_real_scenario.py missing_module --config config.yaml --checkpoint session-missing-module.json
python main.py --config config.yaml --checkpoint session-missing-module.json "real scenario: missing_module"
python enhancements\tools\checkpoint_summary.py session-missing-module.json
```

异步提交与归档：

```powershell
python main.py --config config.yaml --checkpoint session-async.json --async "Run a long CPU job and archive the result"
python main.py --config config.yaml --checkpoint session-async.json --archive-latest
```
