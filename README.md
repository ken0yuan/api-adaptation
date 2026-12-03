# api-adaptation

接收一批 PyTorch API、目标版本和 torch_npu 开发分支，检查已有测试，补齐功能用例，在 NPU 上验证。有效用例暴露实现缺口时，继续修改实现并复测；最后交回每个 API 的测试文件、设备报告和处理结论。

[查看API 适配流程图](docs/workflow.md)

## 目录结构

```text
api-adaptation/
├── SKILL.md                         # 调用方需要提供的输入、执行步骤和交付约定
├── steps/                           # 从查策略、生成用例到审核、适配和交付
├── subskill/review-torch-npu-api-ut/ # Step 1 使用的用例审核子技能
├── references/
│   ├── API-Testcase-relationship.md # 逐 API 结果与覆盖记录的字段说明
│   └── core/                        # 按三级分类查找 NPU 适配思路
├── examples/                        # 与分类参考配套的实现示例
├── docs/                            # 已有适配案例与复盘
├── scripts/                         # 清单交接、设备执行、证据归档与状态更新
└── tests/                           # 上述工具的回归测试
```

## 调用方式

**从 AI_LOOP 接任务。** 主控在 Step 4 交付本次运行目录和计划项。沿用其中的 API 清单、版本、策略表、解释器、源码、开发分支和结果位置。[主控交接约定](../AI_LOOP/steps/step4-subagent_development.md)

**独立调用。** 在已加载该 skill 的 Claude Code 会话里，可以这样发起任务。将尖括号替换为本次环境的实际路径；目标版本应与解释器中安装的构建一致。[完整输入清单](SKILL.md)

```text
/api-adaptation 验证 PyTorch 2.15 的 torch.nn.attention.flex_attention.flex_attention，覆盖输出和反向梯度，在 NPU 上执行并交回逐 API 报告。
测试环境：<Python 路径、环境加载脚本>；源码：<PyTorch 目录>、<torch_npu 目录及开发分支>。
策略：<SQLite 路径>，表 API支持数据_2.15；API 文档：<本次 HTML 路径>；结果目录：<本次工作目录>。
```

## 一个 API 怎样走到交付

以上面的 `flex_attention` 为例，Step 0 先查本次版本表里的策略。需要补用例时，Step 0.1 把完整 API 名、类别和文档交给同级的 [gen-torch-npu-api-ut](../gen-torch-npu-api-ut/README.md)，把生成的测试写入开发分支的 `test/api_supplement/` 并运行。随后 Step 1 审查场景是否测全、断言是否验证了声称的用法。[策略查询](steps/step0-testcase_check.md) · [生成与运行](steps/step0.1-testcase_development.md) · [用例验收](steps/step1-testcase_validation.md)

| 审核时看到什么 | 下一步 |
| --- | --- |
| 用例声称验证反向梯度，实际只比较了前向输出 | 指出缺少的梯度调用或断言，回 Step 0.1 修正用例，再由 Step 1 验收。 |
| 用例正确执行了目标操作，实测结果偏离目标版本的预期 | 保留原用例和失败证据。[Step 2](steps/step2-scheme_design.md) 查对应分类参考、结合源码定方案；[Step 3](steps/step3-code_development.md) 实施、构建并复跑原用例和相关回归。 |
| 只需补测试，规定的用例已通过验收 | 按本批范围汇总实测结果，进入[结果交付](steps/step4-result_handoff.md)。改过实现的项在交付前还要经过[代码复核](steps/step3.1-code_review.md)。 |

需要 GPU 对照时，Step 1 验收用例后转交同一版测试；有效用例在 NPU 上测出失败时也可以送 GPU。两端的执行结果分别记录。[GPU 交接约定](steps/step1.1-gpu_handoff.md)

## 输出与续跑

从结果目录打开 **`api-loop/result.json`**，按 `results[].api` 找到目标项。看 `execution` 和 `report` 核对 NPU 执行结果，看 `device_validation.cuda` 核对 GPU 结果或待验证原因。报告路径相对结果目录，`test_files[]` 路径相对本批 torch_npu 源码仓。[结果字段说明](references/API-Testcase-relationship.md)

续跑时沿用本批任务状态文件（默认 `adapt-information.json`），对照正名对应的 `api-status` 和结果项的 `next_step` 接着处理。存在阻塞时交回原因、已有证据和恢复位置，由调用方负责后续提交与发布。

<a id="如何参与规则开发"></a>

## 协同开发

参与生成器开发时，可在[审核子技能的场景注意事项](subskill/review-torch-npu-api-ut/SKILL.md#场景审核注意事项)补充容易漏测的输入或行为。分类规则、适配参考和代码示例的维护位置见[协同开发指南](../AI_LOOP/docs/collaborative-development.md)。
