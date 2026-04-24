# HPC Agent 重构蓝图

## 目标

把旧项目 `D:\Agent\HPC` 从“提示词驱动的易漂移代理”重构成“状态机驱动的可恢复执行器”，重点解决以下问题：

- 作业失败后回退层级混乱，MPI/module 错误错误地触发 Python 重写
- 没有先探测 `sinfo` 就写分区，导致反复 `sbatch` 失败
- 同一轮任务里反复新建脚本文件，出现 `*_final.py` 之类的漂移命名
- 清理工作目录这类破坏性动作没有硬确认闸门
- 监控、恢复、提示词、执行逻辑耦合在一起，主流程不可验证

## 旧项目主要问题

### 1. 规则写在提示词里，不写在控制流里

旧项目虽然在 `llm_hander.py` 写了很多限制，但真正执行时仍由 `main.py` 和 `monitor_service.py` 中的上下文拼接驱动。结果是：

- 规则冲突时没有单一真相来源
- LLM 一旦忽略一条约束，主程序很难阻止错误动作
- 出错后经常出现“看似遵守规则，实际越级修复”的情况

### 2. 状态推进和恢复分散

旧项目的状态逻辑分散在：

- `main.py`
- `monitor_service.py`
- prompt 内的状态说明

直接后果：

- 运行时失败后的恢复入口不唯一
- 某些错误被恢复到 `WRITE_PYTHON`
- 某些情况下会重复提交、重复建目录、重复写文件

### 3. “检测”与“决策”没有解耦

例如分区、MPI、缺包这些问题，旧项目有部分探测函数，但没有形成固定的分类器。恢复决策仍然依赖 LLM 总结。

这会造成：

- 同类错误在不同轮次被处理成不同路径
- 日志越多，模型越容易被上下文噪音带偏

### 4. 文件重写策略失控

旧逻辑允许在失败后生成新的文件名，而不是原地改写原文件。这样会造成：

- 目录越来越脏
- 真正提交的是哪个脚本变得不明确
- 监控和恢复难以绑定到同一个工件

### 5. 清理目录没有完成闭环确认

旧项目意识到了清理有风险，但没有把“暂停 -> 等用户确认 -> 恢复执行”做成闭环。

## 新架构

重构目录：`D:\Agent\hpc-agent`

核心模块：

- `app/models.py`
  统一定义状态、动作、会话快照、作业结果
- `app/state_machine.py`
  只负责合法推进、失败回退、确认挂起
- `app/failure_classifier.py`
  只负责把日志证据映射到恢复状态
- `app/action_guard.py`
  对 LLM 提议做二次校验，禁止越级动作和文件名漂移
- `app/command_executor.py`
  执行结构化动作，屏蔽破坏性操作
- `app/job_monitor.py`
  只负责等作业结束、抓调度诊断、读日志、返回统一结果
- `app/brain.py`
  只负责向模型取一个 JSON 动作
- `app/prompt_builder.py`
  只负责提供结构化上下文，不内嵌流程控制
- `app/orchestrator.py`
  统一调度状态机、planner、执行器、监控器、检查点

## 核心控制原则

### 1. 单一恢复入口

只有作业结束后，`JobMonitor -> failure_classifier -> StateMachine.recover()` 可以决定恢复到哪里。

禁止：

- 监控模块自己改状态
- planner 直接口头决定回退目标

### 2. 固定恢复映射

当前恢复策略：

- 分区/QOS 错误 -> `WRITE_SLURM`
- MPI module conflict / `cannot load MPI library` / `libmpi.so` -> `WRITE_SLURM`
- 缺少 Python 模块 -> `ENV_PREP`
- Python 运行时错误 -> `WRITE_PYTHON`

这正对应你指出的问题：MPI/module 报错不能回去重写 Python。

### 3. 先探测，再写 Slurm

进入 `WRITE_SLURM` 或 `SUBMITTING` 时，必须给 planner 提供：

- `sinfo -h -o '%P %a %l %D %t %G'`
- 需要 MPI 时的 `module avail/spider`

因此“先看到可用分区，再写脚本”成为默认流程，而不是经验性建议。

### 4. 原地重写，不再派生新文件

新项目新增 `action_guard.py`，明确要求：

- `WRITE_PYTHON` 时只能继续写当前 Python 文件
- `WRITE_SLURM` 时只能继续写当前 Slurm 文件

这会直接阻断 `factorial_sum_mpi_final.py` 这一类漂移命名。

### 5. 破坏性操作必须确认

凡是命中清理/删除规则的命令：

- 不直接执行
- 状态切到 `AWAITING_CONFIRMATION`
- 检查点保存待执行命令
- 只能通过 `python main.py --confirm yes` 恢复

## 推荐迁移顺序

### 第一阶段：控制面替换

先保留旧配置和远程连接信息，只替换主控制流：

- 用新 `state_machine`
- 用新 `failure_classifier`
- 用新 `job_monitor`
- 用新 `orchestrator`

先不要迁移旧 UI 和复杂展示逻辑。

### 第二阶段：保留旧能力，按模块吸收

如果旧项目里还有有价值的逻辑，只允许按职责吸收：

- 日志路径解析增强 -> 吸收到 `job_monitor.py`
- 任务元数据 -> 吸收到独立 metadata 模块
- richer remote probes -> 吸收到 `prompt_builder` 或专门 probe 模块

禁止再把大块逻辑塞回单体 `main.py`。

### 第三阶段：补齐恢复和回放

建议继续补：

- 从 checkpoint 恢复后自动续跑
- 确认拒绝后回到上一个稳定状态的更细化策略
- 按错误类型给出结构化诊断摘要
- 对 LLM 返回做 schema 校验

## 当前这版已落地的硬约束

- 运行时 MPI/module 错误回退到 `WRITE_SLURM`
- 分区/QOS 错误回退到 `WRITE_SLURM`
- 缺包回退到 `ENV_PREP`
- Python 运行时错误回退到 `WRITE_PYTHON`
- 同类文件必须原地重写
- 清理类命令必须显式确认
- `py_compile` 和单元测试已通过

## 下一刀建议

如果你准备做“大手术”，建议下一步不要回旧项目继续缝补，而是直接以 `D:\Agent\hpc-agent` 为新主线，然后分两类迁移：

- 必须迁移的：远程连接细节、真实配置、必要的日志定位增强
- 不应迁移的：旧 `main.py` 里的 prompt 拼接、分散状态推进、重复监控线程、临时补丁分支
