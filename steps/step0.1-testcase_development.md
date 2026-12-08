# Step 0.1：编写用例并在 NPU 上运行

按目标版本 PyTorch 规定的用法编写测试，用本批的 torch-npu 运行，把测试和实际结果交给 Step 1。合法调用在 NPU 上失败时，这条用例就能用于后续适配。

## 输入与入口

| 输入 | 从哪里取，怎样用 |
|---|---|
| 本批 API 和类别 | 从 `api-loop/result.json` 取 `next_step=step0.1` 的条目。`api_full_name` 是要调用的完整入口，`database_api` 是查询策略用的正名。保留任务标识、顺序和前序确定的四类类别。 |
| 目标代码和运行环境 | 用本批的 PyTorch 源码确定功能，在指定开发分支的 torch_npu 仓库写测试，用调用方交接的 Python、环境加载脚本和 NPU 执行。 |
| API文档 | 批量交接或带 `--run-dir` 的单项交接中，`api_doc.path` 为对应API的HTML绝对路径，将其随清单交给生成器 |
| 返工项 | 从 `results[].notes` 取 Step 1 指出的原调用、预期结果和证据，连同现有用例交给生成器。已有适配方案继续沿用。 |

**AI_LOOP 批量调用。** 从原始运行目录按计划项准备清单。`--plan-step` 填主控计划中的步骤名，`--database` 指向这批任务的策略库。

```bash
python3 <skill目录>/scripts/testcase_batch_handoff.py \
  --run-dir <本次运行目录> --plan-step <计划项> --database <策略数据库> \
  --write <本次尝试目录>/generator-input.json
```

主会话在派发前用同一脚本及同一 `--run-dir`、`--plan-step`，把 `--write` 换成 `--received <实际收到的整批JSON>`，核对数量、全名和顺序，将结果保存为 `generator-received.json`。核对通过后按原清单逐项派发。

**单独调用。** 按 API 准备下方交接输入。返工时追加 `--repair-results <本次result.json>`；批量入口会自动带入。

```bash
python3 <skill目录>/scripts/prepare_testcase_handoff.py \
  --database <策略数据库> --table "<本次策略表名>" --api <完整API> \
  --category <前序确定的类别> --task <任务标识> --execute-npu
```

可用 `--run-dir <本次运行目录>` 代替 `--table` 按 venv 选表。没有单独的任务标识时省略 `--task`。缺类别时请调用方补齐；前序策略发生变化时回到 [Step 0](step0-testcase_check.md) 核对。

## 第一步：按 API 派发生成任务

主会话用 `Agent(subagent_type: general-purpose)` 派发，每个生成子代理只处理一个完整 API，生成与返修中的子代理同时最多 6 个。首轮和返工均使用下列派发消息。发送前，把本文「按目标版本的公开用法编写测试」一节正文原样填入末尾占位处，随该 API 的材料一次交齐。

> 只处理 <完整 API 名>。使用 <本项完整交接条目，含类别、API 文档及已有返工意见>、<目标版本源码及开发仓路径>、<指定 NPU 运行环境> 和 <本项尝试目录>。执行已安装的 `gen-torch-npu-api-ut/SKILL.md` 及对应类别规范，按 <本文件绝对路径> 的「单项生成与运行约定」生成用例并完成测试。交回本项快照、报告、退出码和日志；若运行受阻，交回原因及已取得的材料。
>
> <按目标版本的公开用法编写测试：填入本节正文，含四条约束和 README、flake8 自检交付要求>

当前层没有 Agent 工具时，将同一条目交上层代发。

## 第二步：逐项收件并送审

每收到一个 API 的测试结果，释放该生成名额，按下方命令登记本项结果，同时继续派发待生成的 API。按 [Step 1](step1-testcase_validation.md) 对本项单开独立只读审核；审核子代理同时最多 6 个。审核名额已满时，本项排队，有空位即送审。两类名额独立，允许 6 个生成与 6 个审核同时进行。

```bash
python3 <skill目录>/scripts/npu_handoff.py record \
  --source <torch_npu源码仓> --results <本次result.json> --require-junit \
  --snapshot <本次尝试目录>/snapshot.json --execution <pass|fail|skip|partial|blocked> \
  --report <本次报告或阻塞记录> --log <本次原始日志>
```

无法启动时传 `blocked` 和阻塞记录，可以省略 `--log`。测试或 helper 被修正后，另建目录、重新取快照并执行；同批续跑可复用仍与当前文件一致的材料。

### 登记字段

| `results[]` 字段 | 交给 Step 1 的内容 |
|---|---|
| `task`、`api`、`database_api`、`api_full_name`、`generator_category`、`api_adaptation_type`、`classification_source` | 本次任务身份和类别，沿用准备脚本的记录。分类需更正时，将原来源和生成器反馈交 `scripts/apply_testcase_feedback.py`，只更新本次策略表的正名行；计算类对应数据库的 `算子类API`，其余三类沿用原分类对应值。 |
| `generation`、`test_files[]` | 实际生成状态和仓内文件。正确用例测出实现失败时，登记 `generation=generated`、`execution=fail`。 |
| `execution`、`report`、`device_validation.npu` | 本轮 NPU 实测结果、相对结果目录的报告路径，以及本次快照和日志。 |
| `notes`、`next_step` | 记录未完成项、阻塞点或失败调用。已生成项交 `step1`；生成失败记 `generation=failed`，说明原因并继续处理其余 API。 |

## 第三步：根据审核结果裁决

主会话沿用 Step 1 的判定规则处理每项审核意见。确认是用例问题时，只将这个 API 和具体返修原因重新派给生成子代理，复测后再独立审核；有效用例暴露的实现失败按原适配流程处理。

## 单项生成与运行约定

### 按目标版本的公开用法编写测试

涉及设备的 API，以目标版本 PyTorch 在 GPU 上对用户提供的全部功能为应测范围。某项用法要求特定 GPU、驱动或依赖时，保留用例并写明运行前提。设备无关的 API 直接按其公开行为测试。

按派发时指定的生成 skill 和类别规范，将测试写入本批 **torch_npu 源码仓**的 `test/api_supplement/`。NPU 实现位于 op-plugin 时，仍从用户使用的 PyTorch 入口发起调用。

GPU 走公开入口，NPU 走该入口的正式 `transfer_to_npu` 映射或通用 API 的 NPU 分发路径。两端各自准备设备、流和进程，用等价输入、相同的初始状态和调用次序，按同一预期检查这次调用的结果。首轮和返工都遵守以下要求：

- **禁止因为 NPU 缺入口就省略、跳过或提前结束正向用例。** 在测试方法内发起合法调用，让缺失入口的错误出现在本项结果里。环境未就绪时保留用例，记录缺少的运行条件。
- **禁止在 GPU 上要求成功，却在 NPU 上把同一合法调用的报错写成预期。** 只有上游规定应拒绝这组输入时，才检查相应异常及原因。
- **禁止用其他入口、测试临时补的映射或替身的成功代替公开调用成功。** 这些手段可以辅助定位问题，原调用及其断言仍要保留。
- **禁止在返工时把已暴露差异的功能换成更容易通过的检查。** 原用例测的是实际创建、读写或等待，就要继续验证这个操作；查签名、缺参报错只能作为补充。

按 torch_npu 仓库的 `test/api_supplement/README.md` 和 flake8 配置自检，在独立工具环境运行所需插件，交回命令、输出和退出码。生成器负责测试代码，产品实现交后续适配步骤处理。

### 在 NPU 运行并交回证据

AI_LOOP 任务从 AI_LOOP 根目录执行下面一行，`RUN` 为批次目录。独立调用时激活调用方指定的环境。快照和用例都在同一 shell 中运行。

```bash
source "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["activate"])' "$RUN/basic_information.json")" || exit 1
```

每次运行用一个尝试目录。先保存将要执行的测试、helper 和数据的快照。已有 `adaptation` 的项追加 `--results <本次result.json>`，绑定原方案。

```bash
python "$SKILL_DIR/scripts/npu_handoff.py" snapshot \
  --source <torch_npu源码仓> --api <完整API> \
  --test-file <仓内相对路径> --output <本次尝试目录>/snapshot.json
```

多个文件重复传 `--test-file`，用 `--extra-path` 带上依赖的文件。

沿用本批选卡、分布式配置和超时。`ATTEMPT` 是尝试目录的绝对路径；按仓内相对路径逐文件运行，保留原进程退出码。

```bash
if ASCEND_WORK_PATH="$ATTEMPT" RUN_SUPPLEMENT_API_TESTS=1 python \
  "$SKILL_DIR/scripts/run_npu_unittest.py" --source "$TORCH_NPU" \
  --file "$TEST_FILE" --attempt "$ATTEMPT" >"$LOG" 2>&1; then rc=0; else rc=$?; fi
printf '%s\n' "$rc" >"$LOG.exit"
```

保存本次的原始日志、退出码、生成器的 UT 报告，以及 `unittest/<仓内相对路径>/` 下的 `junit.xml` 和 `execution-result.json`。生成器提供汇总报告时保留原件和该 API 的逐例结果。报告工具依赖 xmlrunner 和 lxml；缺少时用目标解释器将匹配版本装入独立目录，并设置 `NPU_JUNIT_TOOLS`。运行中断时保留实际取得的材料。
