# `torch.amp.GradScaler.update` 的 NPU 缩放值回写

## 用户调用

```python
import torch
import torch_npu

p = torch.nn.Parameter(torch.tensor([2.0], device="npu"))
opt = torch.optim.SGD([p], lr=0.1, foreach=False, fused=False)
scaler = torch.amp.GradScaler("npu", init_scale=4.0, growth_interval=1)
for grad, expected_scale in [(4.0, 8.0), (float("inf"), 4.0)]:
    opt.zero_grad(set_to_none=True)
    scaler.scale(p.sum() * grad).backward()
    scaler.step(opt)
    scaler.update()
    assert scaler.get_scale() == expected_scale
```

用 `scaler.step(opt)` 生成本轮溢出标志。分别观察有限梯度后 scale 增长和溢出后 scale 回退。

## PyTorch 汇总标志后调用更新算子

`../pytorch/torch/amp/grad_scaler.py`

```python
            torch._amp_update_scale_(
                _scale,
                _growth_tracker,
                found_inf_combined,
                self._growth_factor,
                self._backoff_factor,
                self._growth_interval,
            )
```

`update()` 默认从优化器状态取出溢出标志，合并后把 scale 和增长计数交给本设备的实现。

## 手写配置注册对应的 NPU 实现

`third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml`

```yaml
  - func: _amp_update_scale_(Tensor(a!) self, Tensor(b!) growth_tracker, Tensor found_inf, float growth_factor, float backoff_factor, int growth_interval) -> Tensor(a!)
    op_api: all_version
```

构建时由这条源声明生成 NPU 注册和转发入口。

## scale 更新写回已有设备状态

`third_party/op-plugin/op_plugin/ops/opapi/AmpUpdateScaleKernelNpuOpApi.cpp`

```cpp
  EXEC_NPU_CMD(
      aclnnAmpUpdateScale,
      current_scale,
      growth_tracker,
      found_inf,
      growth_factor,
      backoff_factor,
      growth_interval,
      current_scale,
      growth_tracker);
```

用户调用 `scaler.update()` 后，上游汇总溢出值并调用 `torch._amp_update_scale_`。CANN 的最后两个参数指向原 scale 和计数器，调用后下一轮可以直接读取新值。

## NPU 改动范围

修改上面的 YAML 源登记和 `third_party/op-plugin/op_plugin/ops/opapi/AmpUpdateScaleKernelNpuOpApi.cpp`。沿用负责生成溢出标志的解缩放路径。
