# `torch.optim.SGD.zero_grad` 的 foreach 原地清零

## 用户调用

```python
import torch
import torch_npu

params = [torch.nn.Parameter(torch.tensor([2.0], device="npu")) for _ in range(49)]
opt = torch.optim.SGD(params, lr=0.1, foreach=True, fused=False)
for p in params:
    p.grad = torch.ones_like(p)

saved_grads = [p.grad for p in params]
opt.zero_grad(set_to_none=False)
for param, grad in zip(params, saved_grads):
    assert param.grad is grad
    assert not grad.count_nonzero().item()
```

保留原梯度对象并逐个检查清零。文件路径以 torch_npu 仓库为起点，`../pytorch` 指同级上游仓库。

## zero_grad 汇集梯度后原地清零

`../pytorch/torch/optim/optimizer.py`

```python
                for per_dtype_grads in per_device_and_dtype_grads.values():
                    for grads in per_dtype_grads.values():
                        torch._foreach_zero_(grads)
```

用户显式传 `set_to_none=False`。优化器收集仍存在的梯度，按设备和 dtype 分桶，每桶调用一次 `torch._foreach_zero_`。

## 手写配置注册对应的 NPU 实现

`third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml`

```yaml
  - func: _foreach_zero_(Tensor(a!)[] self) -> ()
    op_api: all_version
```

构建时由这条源声明生成 NPU 注册和转发入口。

## NPU 按组将梯度写成零

`third_party/op-plugin/op_plugin/ops/opapi/ForeachZeroInplaceKernelNpuOpApi.cpp`

```cpp
void _split_and_exec_npu_cmd_zero(at::TensorList tensors1)
{
    size_t tensor_count = tensors1.size();
    size_t max_tensor_count = SINGLE_FOREACH_OP_TENSOR_COUNT;

    if (tensor_count <= max_tensor_count) {
        EXEC_NPU_CMD(aclnnForeachZeroInplace, tensors1);
        return;
    }
    size_t loop_time = tensor_count / max_tensor_count;

    for (size_t i = 0; i < loop_time; i++) {
        at::TensorList temp_tensors1(tensors1.data() + i * max_tensor_count, max_tensor_count);
        EXEC_NPU_CMD(aclnnForeachZeroInplace, temp_tensors1);
    }

    size_t remaining_count = tensor_count % max_tensor_count;
    if (remaining_count) {
        at::TensorList temp_tensors1(tensors1.data() + loop_time * max_tensor_count, remaining_count);
        EXEC_NPU_CMD(aclnnForeachZeroInplace, temp_tensors1);
    }
}
```

快路径通过 `_foreach_zero_` 调这个函数。49 个梯度也按 48+1 下发，不替换 `param.grad` 对象。

## NPU 改动范围

修改上面的 YAML 源登记和 `third_party/op-plugin/op_plugin/ops/opapi/ForeachZeroInplaceKernelNpuOpApi.cpp`。这一例用现成梯度直接进入清零。
