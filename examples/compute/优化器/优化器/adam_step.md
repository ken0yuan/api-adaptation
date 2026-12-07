# `torch.optim.Adam.step` 的 foreach 更新

## 用户调用一次 Adam.step

```python
import torch
import torch_npu

params = [torch.nn.Parameter(torch.ones(2, device="npu")) for _ in range(25)]
opt = torch.optim.Adam(params, lr=0.05, foreach=True, fused=False)
for p in params:
    p.grad = torch.full_like(p, 0.5)
opt.step()
torch.testing.assert_close(params[-1].detach().cpu(), torch.full((2,), 0.95))
torch.testing.assert_close(opt.state[params[-1]]["exp_avg"].cpu(), torch.full((2,), 0.05))
torch.testing.assert_close(opt.state[params[-1]]["exp_avg_sq"].cpu(), torch.full((2,), 0.00025))
```

检查末项能暴露尾批漏处理。以下文件路径以 torch_npu 仓库为起点，`../pytorch` 指同级上游仓库。

## Adam 将同组梯度交给标量重载

`../pytorch/torch/optim/adam.py`

```python
        torch._foreach_lerp_(
            device_exp_avgs, device_grads, cast(float, 1 - device_beta1)
        )

        torch._foreach_mul_(device_exp_avg_sqs, beta2)
```

```python
        torch._foreach_addcmul_(
            device_exp_avg_sqs, scaled_device_grads, device_grads, value
        )
```

用户显式选择 foreach，`Adam.step` 进入 `_multi_tensor_adam`，按 dtype 和 device 分组。普通浮点 beta 下，第一句将第一矩向梯度插值。第二句先衰减第二矩，再由 Addcmul 将梯度乘积加到同一组缓冲区。即使 beta2 是设备 Tensor，这段上游代码也会先对梯度缩放，再给 Addcmul 传 Python 标量 `1.0`。

## 生成入口按 Scalar 重载接住 Addcmul

`torch_npu/csrc/aten/RegisterNPU.cpp`

```cpp
m.impl("_foreach_addcmul_.Scalar",
TORCH_FN(wrapper_NPU_Scalar__foreach_addcmul_));
```

输入是 NPU 张量列表，分派器命中 PrivateUse1 wrapper。对应手写源配置是 op-plugin YAML 的 `_foreach_addcmul_.Scalar`，它同时声明了 op-api 与 DVM 路径。

## op-plugin 选择 DVM 或 ACL 路径

`third_party/op-plugin/op_plugin/OpInterface_2.cpp`

```cpp
    if (lazy_fusion::IsEnabled()) {
            lazy_fusion::_foreach_addcmul_(self, tensor1, tensor2, value);
            return;
        }
    return op_api::_foreach_addcmul_(self, tensor1, tensor2, value);
```

生成接口检查输入格式之后才选择运行路径。普通 eager 直接进入 op-api。启用 DVM 时，DVM wrapper 允许合并的输入走 fusion，其他输入交回同一 op-api 实现。

## ACL 分批更新同一组第二矩

`third_party/op-plugin/op_plugin/ops/opapi/ForeachAddcmulScalarKernelNpuOpApi.cpp`

```cpp
  _split_and_exec_npu_cmd_addcmul_scalar(input, tensors1, tensors2, scalar, input, true);
```

```cpp
  size_t tensor_count = input.size();
  size_t max_tensor_count = is_inplace ? 16 : 12;
  size_t loop_time = tensor_count / max_tensor_count;

  at::Scalar scalar_ = op_api::adaptToDouble(scalar, input);
```

已通过 SoC、输入约束和快路径检查的 Addcmul 在这里以输入第一组同时作为输出，下发 `aclnnForeachAddcmulScalarV2`。25 个输入分 16 和 9 个，三个列表与结果缓冲区始终同索引。Lerp 的对应实现位于 `ForeachLerpScalarKernelNpuOpApi.cpp`，原地调用以 24 为上限，本例分 24 和 1 个。两次更新都作用于上游持有的矩，Adam 随后用它们计算参数增量。

## NPU 改动范围

本例聚焦 Adam 二阶矩的 `_foreach_addcmul_.Scalar`。修改 `third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml` 中对应的 op-api 和 DVM 登记、`third_party/op-plugin/op_plugin/ops/dvm/lazy_fusion_ops.cpp` 中的原地 Scalar 包装，以及 `third_party/op-plugin/op_plugin/ops/opapi/ForeachAddcmulScalarKernelNpuOpApi.cpp` 中的原地 Scalar 实现。Lerp 和 Mul 沿用现有实现。
