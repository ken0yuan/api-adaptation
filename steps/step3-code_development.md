# Step 3：实施适配并复测

在本批开发分支实现 Step 2 登记的改法，加载本轮构建，用原来失败的调用验证功能。修复和相关回归通过后交 Step 3.1 复核。批内逐 API 保留进度，共用同一底层改动的入口分别验证。

## 输入与入口

| 输入 | 核对内容 |
|---|---|
| `api-loop/result.json` 中的当前项 | `next_step=step3`，`adaptation.design` 指向已登记方案，内容与 `sha256` 一致。续跑时一并读取本次实施标识和已完成的修改。 |
| `adaptation.baseline` 及方案引用的证据 | 查原失败用例、预期、原始错误、设备和实际加载的构建。构建或加载问题取首个相关错误及命令。 |
| 本批开发分支、源码和解释器 | 核对 torch_npu、涉及的 op-plugin 版本、分支与当前 diff，保留已有工作。AI_LOOP 调用时从本批 `basic_information.json` 取解释器和构建记录。 |

方案文件还没绑定到该 API 时，回 [Step 2](step2-scheme_design.md) 完成登记。原失败在相同条件下已有实测证据时直接实施；记录与当前基线不符时先复现。

## 第一步：修改实际执行的代码

从方案中的文件和符号开始实施。插件算子、注册声明和模板在 `op_plugin_source` 的开发分支修改，torch_npu 接口和公开 API 回归用例在 `torch_npu_latest_source` 的同名分支修改。分别核对两仓的 diff，包含新增文件。仅在测试里补别名、换入口或放宽断言，不能交付用户需要的功能。

先看分支的 `version.txt`。对多版本共用的代码，从目标版本起启用新路径，保留更早版本原有行为；同一版本号下的 nightly 接口有差异时，沿用仓内能区分该能力的条件。新增的声明、定义及符号引用都要受相应条件保护。结合受影响的版本取得编译或运行证据，在报告中区分已验证的版本和仍待验证的版本。见[兼容写法](../references/cuda-and-compatibility.md#在共享源码中隔离新接口)。

## 第二步：构建并确认本次实现已加载

记录本次涉及的每个仓库、提交、实际 diff 和构建命令。编译前核对本批 op-plugin 差异，包含新增、修改和删除。下方构建脚本将这份 diff 保存到 `RUN_DIR/opplugin/build-diffs/<本次构建>/source.patch`。复测通过后随结果交回该路径，可从 `basic_information.json` 的 `last-torchnpu-wheel-sources.opplugin.source_diff.path` 读取。修改 torch_npu 或 op-plugin 后，按该分支的构建流程重新编译并打包。op-plugin 由 torch_npu 集成时，确认构建使用本次修改的 op-plugin 源码，再生成包含该改动的 torch-npu wheel。构建失败时沿首个相关错误修复。

AI_LOOP 双仓任务从 AI_LOOP 根目录加载 `basic_information.json` 的 `activate` 指向的环境脚本。激活后，下面的 `python` 就是本批的 `venv/bin/python`。构建脚本核对两仓都在本批开发分支，从 torch_npu 根目录编译，把新 wheel 归档到 `data/wheels/builds/<run-id>/<sha256>/` 并登记到 `last-torchnpu-wheel`。

```bash
source "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["activate"])' "$RUN/basic_information.json")" || exit 1
WHEEL=$(python "$SKILL_DIR/scripts/build_step3_wheel.py" --run-dir "$RUN") || exit 1
python -m pip install --no-deps --force-reinstall "$WHEEL" || exit 1
```

同批多个 API 验证同一版实现时共用这个 wheel。同批再次编译时，脚本先还原上次生成的内容，保留同文件中其他行的新适配，再相对 Step 3 的分支起点保存累计 diff。新适配直接修改了生成行时，脚本保留现场并指出文件。任一仓的实现再改就重新构建；仅修用例时沿用已验证的构建。独立调用或旧单仓任务沿用原分支的构建命令，归档并安装本轮 wheel。旧 AI_LOOP 任务仍用 `task_torchnpu_wheel.py --basic-information "$RUN/basic_information.json" --built-wheel "$BUILT_WHEEL"` 登记。整批删除时清理该批构建包，单个 API 撤项时保留同批共用的包。

## 第三步：原样重跑失败调用，再测受影响的入口

在新的尝试目录保存执行前快照，`--results` 将它绑定到本版方案。`TEST` 是相对 torch_npu 源码仓的路径；多个文件重复传 `--test-file`，helper 或数据用 `--extra-path`。

```bash
python "$SKILL_DIR/scripts/npu_handoff.py" snapshot \
  --results "$RUN/api-loop/result.json" --api "$API" --source "$TORCH_NPU" \
  --test-file "$TEST" --output "$ATTEMPT/snapshot.json"
```

1. 用原输入、初始状态、调用顺序和预期断言复测同一公开入口。原来在前一步报错的，本轮要继续执行到最终结果或副作用。用已激活的 venv 的 `python` 调用 [Step 0.1 的 unittest 入口](step0.1-testcase_development.md#在-npu-运行并交回证据)逐文件运行，沿用 `ASCEND_WORK_PATH="$ATTEMPT"`。脚本核对实际加载的包与本批登记的 wheel。独立探针在同一任务环境沿用原命令。
2. 在新构建上直接复跑已有回归用例，覆盖方案列出的相邻入口和下游用法。只有发现用例的实际调用或断言没有验证它声称的功能，或应测场景缺少用例时，才记录具体缺口，交回 [Step 0.1](step0.1-testcase_development.md) 修正或补充用例，再由 [Step 1](step1-testcase_validation.md) 重新验收。有效用例仍测出实现错误时，留在 Step 3 修复实现。
3. 在 `report.md` 并列记录原预期、修复前实测及修复后实测；为受影响的入口和下游用法列出用例、关键断言和观察值。注明运行命令、设备、wheel 及退出码，原始输出留在本次 `test.log`。

按实际结果登记 NPU 尝试。所有应测项均执行并通过填 `pass`，断言失败或实现报错填 `fail`，未跑齐填 `partial`，全跳过填 `skip`，环境阻塞填 `blocked`。尚未开始保持 `not_run`；阻塞且没有执行日志时可省略 `--log`。

```bash
python "$SKILL_DIR/scripts/npu_handoff.py" record \
  --source "$TORCH_NPU" --results "$RUN/api-loop/result.json" \
  --snapshot "$ATTEMPT/snapshot.json" --execution "$EXECUTION" \
  --report "$ATTEMPT/report.md" --log "$ATTEMPT/test.log" --require-junit
```

独立探针用原始执行日志登记，省略 `--require-junit`。

## 输出与恢复记录

按 [Step 1](step1-testcase_validation.md) 核验本轮材料并同步状态。设计或实施期间新增、修改或移除了测试、共用 helper 或测试数据时，给所有受影响的 API 重新保存快照、跑 NPU，用新版材料交 Step 1 复审。验收后由 [Step 1.1](step1.1-gpu_handoff.md) 在新的请求目录发送这些 API 的 GPU 复测。旧结果只对应旧文件。仅改 NPU 实现时仍须用新构建复测 NPU；已有 GPU 对照经核对与当前用例、文件哈希和参考环境匹配时可复用。

加载改后的实现，用原用例复测仍失败时，按下面三个问题判断还能怎么适配。

1. **这个用法必须做到什么？** 对照目标版本的 API 约定和 GPU 行为，写清给定输入后，用户应当观察到什么结果或副作用。CUDA 内部选用的接口只是实现这个行为的一种办法。
2. **失败能说明哪一层受限？** 从第一处失败追到施加限制的代码。某个接口拒绝这组输入，只能说明这条路径受限。判断为硬件限制，需要目标型号的规格或能单独验证底层能力的实测，并说明这个用法为什么必须依赖该能力。
3. **换条路，原用例还会失败吗？** 从失败调用出发，选一个能绕开它的具体改法。比如算子拒绝某种精度，可尝试用更高精度计算再按约定返回；算子只接受连续张量，可尝试内部转换，再用原断言核对步幅、共享或写回。报告里指明替代接口或要改的代码，附原用例的实测结果。若从源码就能排除该改法，指出它会破坏哪条 API 约定及对应代码。几个入口最终落到同一失败调用，仍只验证了一条路径。

有改法就继续验证，需要换方案就回 Step 2。只有能说明换一种实现为什么仍绕不开这项限制时，才建议撤回。在该 API 本次复测的 `report.md` 记录实际改动、加载的构建、失败日志和判断依据，结论只覆盖已证实受限的用法。

| 本次结果 | 下一步 |
|---|---|
| 原功能及相关回归通过 | 回读 `待适配 / step3.1`，将最终 diff、改前证据、构建及回归报告交 [Step 3.1](step3.1-code_review.md)。复核批准后才交 Step 4。 |
| 方案仍成立，实现或回归仍失败 | 保留 `待适配 / step3`。根据实际错误修复，在新尝试目录重跑原用例和受影响的回归。 |
| 新证据推翻了根因，或需要改变接口契约、增加仓库或依赖 | 保存当前 diff 和日志，在 Step 1 状态同步命令上加 `--api "$API" --decision revise --reason "<新证据及修订原因>"`。回读 `待适配 / step2`，等新版方案登记后恢复实施。 |
| 生成的用例有缺陷 | 按 Step 1 的返工入口交 Step 0.1，在 `notes` 记录要修的调用、断言及已经证实的实现缺口。实施改动引入的回归由 Step 3 补测。 |
| 构建或设备环境受阻，暂时无法完成验证 | 向调用方交回未完成进度、日志位置和下一次应执行的命令，保留活动任务、方案和失败用例。恢复时从本轮分支及已验证的构建继续。 |

同批其他 API 已通过，不改变本项的去向。只有基线结果、设计稿或未经验证的改动时，本项继续留在对应的设计或实施步骤。
