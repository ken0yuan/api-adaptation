# `torch.optim.Adagrad.step` 的 COO 梯度归并

## 用户调用

```python
import torch
import torch_npu

def run(device):
    p = torch.nn.Parameter(torch.ones((3, 2), device=device))
    opt = torch.optim.Adagrad([p], lr=0.1, foreach=False, fused=False)
    for scale in (1.0, 1.2):
        indices = torch.tensor([[0, 0, 2], [1, 1, 0]], device=device)
        values = torch.tensor([0.4, 0.2, -0.7], device=device) * scale
        p.grad = torch.sparse_coo_tensor(indices, values, p.shape, device=device)
        assert not p.grad.is_coalesced()
        opt.step()
    return p.detach().cpu(), opt.state[p]["sum"].cpu()

torch.testing.assert_close(run("npu"), run("cpu"), atol=2e-5, rtol=2e-4)
```

重复坐标 `(0, 1)` 的两项应先相加，随后参与累加平方和。路径以 torch_npu 仓库为起点，`../pytorch` 指同级上游仓库。

## Adagrad 在更新累加器前触发归并

`../pytorch/torch/optim/adagrad.py`

```python
        if grad.is_sparse:
            grad = grad.coalesce()  # the update is non-linear so indices must be unique
            grad_indices = grad._indices()
            grad_values = grad._values()

            state_sum.add_(_make_sparse(grad, grad_indices, grad_values.pow(2)))
```

用户的 `opt.step()` 把未归并的 COO 梯度交给单张量分支。这里调用 `grad.coalesce()`，未归并张量触发内部 `aten::_coalesce`，然后才更新 Adagrad 的 sum。

## 稀疏注册接住 NPU COO 张量

`third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml`

```yaml
  - func: _coalesce(Tensor self) -> Tensor
    sparse: [v2.1, newest]
```

代码生成把该声明转换为 `SparsePrivateUse1` 的注册。生成 wrapper 通过 `op_plugin::_coalesce_sparse` 调用手写实现。

## CANN 合并重复位置

`third_party/op-plugin/op_plugin/ops/opapi/sparse/SparseCoalesceKernelOpApi.cpp`

```cpp
    at::Tensor new_values = at::zeros(new_values_size, values.options());
    EXEC_NPU_CMD(aclnnCoalesceSparse, unique_len, unique_indices, indices_t, values, new_indices_t, new_values);
    at::Tensor new_indices = new_indices_t.transpose(0, 1).to(at::kLong);
    SparseTensor dst = ::at::native::_sparse_coo_tensor_unsafe(new_indices, new_values, self.sizes())._coalesced_(true);
    return dst;
```

FP32 输入先由去重结果计算新索引和值的大小，ACL 写入两个输出。返回后，上游 Adagrad 在唯一坐标上更新 sum 和参数。

## NPU 改动范围

修改 `third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml` 的 `_coalesce` 稀疏登记和 `third_party/op-plugin/op_plugin/ops/opapi/sparse/SparseCoalesceKernelOpApi.cpp`。归并之后的参数更新沿用现有稀疏算子。
