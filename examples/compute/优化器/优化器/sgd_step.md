# `torch.optim.SGD.step` 的 foreach 动量更新

## 用户调用

```python
import torch
import torch_npu

params = [torch.nn.Parameter(torch.tensor([2.0], device="npu")) for _ in range(49)]
opt = torch.optim.SGD(params, lr=0.1, momentum=0.5, foreach=True, fused=False)
for _ in range(2):
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
expected = torch.full((49, 1), 1.75)
torch.testing.assert_close(torch.stack(params).detach().cpu(), expected)
```

设置 `foreach=True`，让两次 `step()` 都按列表处理参数。第一步建立动量，第二步读取并缩放已有动量。路径基于 torch_npu 仓库根目录，`../pytorch` 指同级的 PyTorch 源码。

## SGD 的第二步缩放上一轮动量

`../pytorch/torch/optim/sgd.py`

```python
    if foreach and not torch.jit.is_scripting():
        func = _multi_tensor_sgd
    elif fused and not torch.jit.is_scripting():
        func = _fused_sgd
    else:
        func = _single_tensor_sgd

            if all_states_with_momentum_buffer:
                torch._foreach_mul_(bufs, momentum)
                torch._foreach_add_(bufs, device_grads, alpha=1 - dampening)
            else:
                bufs = []
```

公开 `SGD.step()` 准备本轮参数和状态后调用 `sgd`。它选择 `_multi_tensor_sgd`。第二步时动量已存在，进入原地 foreach 标量乘。

## 手写配置注册对应的 NPU 实现

`third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml`

```yaml
  - func: _foreach_mul_.Scalar(Tensor(a!)[] self, Scalar scalar) -> ()
    op_api: all_version
    dvm: all_version
```

构建时由这条源声明生成 NPU 注册和转发入口。

## DVM 未接管时转到 eager op-api

`third_party/op-plugin/op_plugin/ops/dvm/lazy_fusion_ops.cpp`

```cpp
void _foreach_mul_(const at::TensorList self, const at::Scalar& scalar) {
  static auto enable = IsEnabled("_foreach_mul_");
  if (!enable || !ForeachBinaryScalar(self, scalar, dvm::BinaryOpType::kMul)) {
    op_api::_foreach_mul_(self, scalar);
    return;
  }
  DumpOp("_foreach_mul_", self, scalar);
  LazyFusionFlush();
}
```

触发条件来自上一步注册。普通 eager 调用走 `op_api::_foreach_mul_`。

## 原地标量乘对同一个动量列表分批

`third_party/op-plugin/op_plugin/ops/opapi/ForeachMulScalarKernelOpApi.cpp`

```cpp
void _split_and_exec_npu_cmd_mul(
    const at::TensorList tensors1,
    const at::Scalar& scalar,
    at::TensorList result_list,
    bool is_inplace) {
  size_t tensor_count = tensors1.size();
  size_t max_tensor_count = is_inplace ? 48 : 24;
  size_t loop_time = tensor_count / max_tensor_count;

  at::Scalar scalar_ = op_api::adaptToDouble(scalar, tensors1);

  if (tensor_count <= max_tensor_count) {
    EXEC_NPU_CMD(aclnnForeachMulScalarV2, tensors1, scalar_, result_list);
    return;
  }
  for (size_t i = 0; i < loop_time; i++) {
    at::TensorList temp_tensors1(tensors1.data() + i * max_tensor_count, max_tensor_count);
    at::TensorList temp_result(result_list.data() + i * max_tensor_count, max_tensor_count);
    EXEC_NPU_CMD(aclnnForeachMulScalarV2, temp_tensors1, scalar_, temp_result);
  }

  size_t remaining_count = tensor_count % max_tensor_count;
  if (remaining_count) {
    at::TensorList temp_tensors1(tensors1.data() + loop_time * max_tensor_count, remaining_count);
    at::TensorList temp_result(result_list.data() + loop_time * max_tensor_count, remaining_count);
    EXEC_NPU_CMD(aclnnForeachMulScalarV2, temp_tensors1, scalar_, temp_result);
  }
}
```

fast path 入口把 self 同时作为输入与结果传给这里。原地批次最多 48 项；49 项执行 48+1 两次设备调用，更新的仍然是 SGD 持有的动量张量。

## NPU 改动范围

修改上面的 YAML 源登记、`third_party/op-plugin/op_plugin/ops/dvm/lazy_fusion_ops.cpp` 中的原地标量乘包装和 `third_party/op-plugin/op_plugin/ops/opapi/ForeachMulScalarKernelOpApi.cpp` 中的原地 Scalar 实现。
