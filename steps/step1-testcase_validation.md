# Step 1：审核用例，判定 API 是否需要适配

逐个 API 核对两件事：上游要求的用法有没有测到，NPU 执行这些用法时有没有得到预期结果。用例缺失交回 Step 0.1；用例有效、实现失败，首次交 Step 2。通过审核的用例按本批设备范围送 GPU 对照，NPU 失败的用例也要保留。

## 输入与入口

| 输入 | 怎样使用 |
|---|---|
| `api-loop/result.json` 和本轮 NPU 尝试目录 | 按 `results[].api` 找到测试与 helper 的快照、报告、JUnit、原始日志及设备结果。 |
| 目标版本的 PyTorch、torch_npu 源码及运行环境 | 从 API 自己的声明确定应测行为，从公开入口追到实际设备实现。核对所用解释器、wheel、源码提交和分支。 |
| Step 3 交回的实施项 | 带上原失败用例、设计里的必测项和新 wheel 的回归结果，逐项核对。 |

默认先审 NPU，再发同一版用例到 GPU。仅要求 NPU 时直接按 NPU 范围验收；仅要求 GPU 时从 GPU 入口开始并保留原 NPU 记录。只做准备或指定其他参考设备时按本轮任务要求执行。

逐 API 检查当前文件与运行快照是否对应：

```bash
python3 <skill目录>/scripts/npu_handoff.py verify \
  --source <torch_npu源码仓> --results <本次result.json> --api <完整API>
```

## 第一步：独立列出应测用法

首次验收，以及目标版本、测试或 helper 变化后，使用 `Agent(subagent_type: Explore)` 开干净的只读会话，调用[用例审核 subskill](../subskill/review-torch-npu-api-ut/SKILL.md)。Step 0.1 每交回一个 API 的测试结果，就为该完整入口单开一次审核；返工复测后也由新的审核员逐项审核。独立复查已有用例时可批量派审，逐个完整入口返回结论。当前层没有 Agent 工具时，请上层原样代发。按 `api-loop/result.json` 的 `results[]` 逐项准备清单：传 `api_full_name` 和本次生成用例采用的 `generator_category`。旧结果缺类别时，从同一 API 的生成交接清单补取。按 `classification_source` 指定的库、表和 `database_api` 读取已有的三级分类；缺项标“未提供”。从本次 `adapt-information.json.api-docs` 取对应 HTML，将路径解析成绝对路径。

> 读取并执行 `<api-adaptation 安装目录>/subskill/review-torch-npu-api-ut/SKILL.md`。目标版本、源码目录和设备范围：<版本、路径、设备>。本次审核条目（Step 0.1 送审只填当前 API 一行；独立复查已有用例时可填多行）：<完整 API 名｜生成类别｜三级分类｜HTML 绝对路径｜测试及 helper 路径｜JUnit 或日志路径>。先读文档和源码，按类别和场景核对适用的审核注意事项，再查用例与运行证据。按完整 API 名和类别返回应测场景、断言及证据位置、漏项和最小补测建议。
> 请分别给出“场景覆盖是否全面”和“断言是否符合所述用法”两项结论，指出具体漏测的输入或有偏差的断言位置。

等审核员交回清单，再由 Step 1 作决定。沿 API 的 YAML（如有）、签名、docstring 及说明行为的注释核对：每个会改变调用结果的条件是否在清单里？没有对应测试的用法也要留下。漏审了某个 API 就补审；对未采纳的发现，写明能推翻它的源码或实际断言。

## 第二步：按真实调用审核用例

先核对目标版本 GPU 公开提供的每项功能在应测清单中都有对应场景。再沿测试中的 GPU 公开调用和 NPU 正式映射或分发路径各走一遍：输入、初始状态和调用顺序是否等价？返回值、状态或副作用是否来自同一次操作？如果 NPU 缺了这个功能，断言能否发现？用本次日志确认实际执行的分支。参考 GPU 缺少运行条件或尚未回传时，保留该场景，GPU 实测结论记为待验证。

| 本次看到的证据 | Step 1 的处理 |
|---|---|
| 默认参数按设备选择了不同路径或解析值 | 依据目标版本文档或源码，核对两端均执行公开操作且断言各自约定的结果。满足时通过，在验证记录中注明默认条件、两端行为和依据；缺少依据时记待核实。显式参数失效、绕过公开调用或漏测仍按对应问题处理。 |
| 合法输入要求成功，两端用例却分别检查成功和报错；或者只测签名、替身，漏了公开调用 | 保留原功能，记 `needs_test`，写清要补的调用和预期结果，交 Step 0.1。只有上游对这组输入规定报错，且断言能区分拒绝原因时，才算覆盖异常场景。 |
| 合法调用在 NPU 入口、迁移映射、后端实现或设备上失败 | 记录预期、实际结果和日志位置。实现缺口首次交 Step 2，已有方案的实施复测交 Step 3。核对 CUDA 原本怎样实现、NPU 已有或需要哪条实现路径。 |
| 同一个 API 既有已证实的实现失败，又漏了其他用法 | 先把原失败调用和证据路径写入返工原因，再交 Step 0.1 补漏项。收到新快照时复查原失败，继续按实现缺口分流。 |
| GPU 支持该用法，用例因 NPU 缺少入口或能力检查返回 False 而跳过 | 打回 Step 0.1，让用例实际尝试同一操作。 |
| 运行用例缺少测试依赖 | 在本批测试环境安装兼容版本，随即重跑原用例。安装失败时保留安装命令和报错。 |
| 审核员建议跳过某种用法 | 引用任务要求或目标版本源码，说明哪条限制适用于这组输入。该 API 仍保留在本批清单中。 |
| 范围内的用法均有对应断言，实际执行行为与预期一致 | 按本次设备范围验收。设备无关的行为可以直接按返回值、状态或异常核对。 |

在本次 `snapshot.json` 旁填写 `snapshot.coverage.json`。按[功能审核记录](../references/API-Testcase-relationship.md#功能审核记录)逐项关联源码、用例和证据。有效用例测出产品失败也属于 `tested`，执行结果仍是 `fail`。某个用例通过，只能证明它实际走到的那条路径。

### NPU 验收条件

- **版本与规范。** 读取 torch_npu 仓库的 `test/api_supplement/README.md`，将该仓 `git rev-parse HEAD` 和该文件 SHA256 记入 `notes`。对照方法命名、设备要求和生成器按类别完成的自检。复用本轮 flake8 命令、退出码和输出；材料缺失先找回，确有用例或规范问题再交回修复。
- **环境与设备。** 核对实际导入的 torch、torch_npu 路径及构建、Python、CANN 和选卡信息。源码目录遮蔽 wheel 时，换用独立验证目录或隔离模式确认。同版本 nightly 续跑可沿用满足要求的环境；明确要求新构建时核查实际 wheel。只有整项 API 的测试都无设备依赖时才列入 `device_independent_apis`。
- **执行证据。** 核对 `RUN_SUPPLEMENT_API_TESTS=1`、完整命令、退出码和逐例日志。需要 NPU 的操作查看真实后端、计算或同步；用例选错设备要补测。用例选对设备但被测算子回退 CPU，保留原日志，将 `execution` 和 `device_validation.npu.execution` 更正为 `fail`。测试里用 CPU 计算参考值或按 API 约定处理 CPU 输入时，按对应行为核对。

## 第三步：送 GPU 对照并处理回传

用例审核通过后进入 [Step 1.1](step1.1-gpu_handoff.md)。沿用本轮快照中的测试、helper 和依赖数据。有效的 NPU 失败或实际环境阻塞也可送 GPU。直连时由脚本等待 Run ID、取回并导入结果；中断后用原配置和目录恢复。走工作站时登记与本次文件匹配的票据，GPU 栏在回传前写明待验证范围。指定其他 CPU/CUDA 服务器时沿用[远程验证入口](../references/remote-validation.md)。

收到结果后，核对提交、选中文件及哈希、环境、JUnit、设备审计和各用例实际分支。按 [GPU 交接约定](../references/wsl-gpu-tests.md)导入已取回的产物。需要手动恢复导入时执行：

```bash
python <脚本目录>/step1_wsl_gpu.py import --config <本批导出配置> --output <本次GPU目录>
```

GPU 结果写入 `device_validation.cuda`。所需场景实际执行并符合预期才记通过；失败、部分执行、全跳过、缺环境或证据分别记录。设备用例回退 CPU 时保留验证未完成的事实。GPU 通过、NPU 失败时查两侧实现；两端都失败时先查共同输入、依赖和上游版本。GPU 揭示用例错误时按下文返工；新文件重新验收后，只为受影响的 API 发送新请求。

<a id="汇总结果并更新状态"></a>
<a id="2-同步本批状态"></a>

## 输出与下一步

执行状态同步，回读 `result.json` 中的 `execution`、`status`、`next_step`，以及 `adapt-information.json` 中正名对应的 `api-status`。`strategy` 保留本批最初的数据库策略；PR 合入后由 AI_LOOP 回填数据库中的支持结论。

```bash
python3 <skill目录>/scripts/record_api_status.py \
  --adapt-information <本批adapt-information.json> \
  --database <策略数据库> --table "<本次策略表名>" --results <本次result.json>
```

| 本次结论 | 去向 |
|---|---|
| 用例待修复 | `step0.1`，保留返工原因及原适配方案。 |
| 已审核的文件还没有对应 GPU 请求，或票据指向旧版 | `step1.1`，登记本次文件，再同步。 |
| 已验证的实现缺口 | `待适配`。首次交 `step2`；已实施的方案回归失败交 `step3`。 |
| NPU 验收通过 | 只补测试的项记 `支持 / step4`；实现改过的项先交 `step3.1`，代码复核通过后进 `step4`。 |
| 本机 NPU 用例尚未执行 | 在 `step1` 运行用例。 |

任务范围、正名或对外标记有冲突时，保留实际结论及脚本诊断，核对原任务清单。功能以外的内存、精度和确定性需求按[四类测试约定](../references/test-types.md)另行评估。

## 返工与恢复

用例需要修改时，先归档旧结果。`--reason` 写明原来的用户操作、缺失的断言、要复测的结果，以及已经发现的实现失败和证据位置。

```bash
<本次Python> <skill目录>/scripts/npu_handoff.py repair \
  --source <torch_npu源码仓> --results <本次result.json> \
  --api <完整API> --reason "<本项具体问题>"
```

脚本将历史保存到 `api-loop/repairs/`，原报告和日志留存，当前设备结果重置为 `not_run`。将 API 和结果文件交给 [Step 0.1](step0.1-testcase_development.md)。返工后的测试仍要验证原操作；收到新快照后从独立审核重新开始。
