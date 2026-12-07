# `torch.amp.GradScaler.step` 的 NPU 解缩放和溢出跳步

## 用户调用

```python
import torch
import torch_npu

p = torch.nn.Parameter(torch.tensor([2.0], device="npu"))
opt = torch.optim.SGD([p], lr=0.1, momentum=0.5, foreach=False, fused=False)
scaler = torch.amp.GradScaler("npu", init_scale=4.0, growth_interval=1)
for grad, expected_param in [
    (4.0, 1.6),
    (float("inf"), 1.6),
    (2.0, 1.2),
]:
    opt.zero_grad(set_to_none=True)
    scaler.scale(p.sum() * grad).backward()
    scaler.step(opt)
    torch.testing.assert_close(p.detach().cpu(), torch.tensor([expected_param]))
    scaler.update()
```

验证首次更新、跳步和随后恢复。路径以 torch_npu 仓库为起点，`../pytorch` 指同级上游仓库。

## GradScaler 根据设备和 dtype 解缩放

`../pytorch/torch/amp/grad_scaler.py`

```python
            for device, per_dtype_grads in per_device_and_dtype_grads.items():
                for grads in per_dtype_grads.values():
                    torch._amp_foreach_non_finite_check_and_unscale_(
                        grads,
                        per_device_found_inf.get(device),
                        per_device_inv_scale.get(device),
                    )
```

`scaler.step(opt)` 在这组非 fused 参数上先解缩放。ATen 根据列表里的 NPU 梯度查解缩放注册，随后 GradScaler 用溢出标志决定是否调用 SGD。

## 手写配置注册对应的 NPU 实现

`third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml`

```yaml
  - func: _amp_foreach_non_finite_check_and_unscale_(Tensor(a!)[] self, Tensor(b!)[] found_inf, Tensor inv_scale) -> ()
    acl_op: all_version
    op_api: all_version
```

构建时由这条源声明生成 NPU 注册和转发入口。

## NPU 解缩放按批共享溢出标记

`third_party/op-plugin/op_plugin/ops/opapi/AmpForeachNonFiniteCheckAndUnscaleKernelNpuOpApi.cpp`

```cpp
    EXEC_NPU_CMD(
        aclnnForeachNonFiniteCheckAndUnscale,
        temp_scaled_grads,
        found_inf,
        inv_scale);
```

NPU 后端的每一批最多 250 个梯度，使用同一个 found_inf。如果批末溢出，前面批次的结果不能覆盖这个状态。本例的 GradScaler 读出这些溢出标记，有溢出时跳过该轮 SGD 调用。

## NPU 改动范围

修改上面的 YAML 源登记及 `third_party/op-plugin/op_plugin/ops/aclops/AmpForeachNonFiniteCheckAndUnscaleKernelNpu.cpp`、`third_party/op-plugin/op_plugin/ops/opapi/AmpForeachNonFiniteCheckAndUnscaleKernelNpuOpApi.cpp` 中对应的解缩放实现。旧 ACL 和 op-api 共用该登记。用户调用 `scaler.update()` 后更新供下一次 `step()` 使用的缩放状态。
