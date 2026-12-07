# `torch.optim.SGD.load_state_dict` 加载 FP32 动量到 FP16 参数

## 用户调用

```python
import torch
import torch_npu

p32 = torch.nn.Parameter(torch.zeros(2, device="npu", dtype=torch.float32))
source = torch.optim.SGD([p32], lr=0.25, momentum=0.5, foreach=False)
p32.grad = torch.tensor([1.0001, -0.75], device=p32.device)
source.step()
checkpoint = source.state_dict()
momentum = source.state[p32]["momentum_buffer"].cpu()

for keep, dtype in [(True, torch.float32), (False, torch.float16)]:
    param = torch.nn.Parameter(torch.zeros(2, device="npu", dtype=torch.float16))
    target = torch.optim.SGD([param], lr=0.25, momentum=0.5, foreach=False)
    with torch.optim.preserve_state_dtype_on_load(keep):
        target.load_state_dict(checkpoint)
    loaded = target.state[param]["momentum_buffer"]
    assert loaded.device == param.device and loaded.dtype == dtype
    torch.testing.assert_close(loaded.cpu(), momentum.to(dtype), rtol=0, atol=0)
```

用同一份检查点分别验证保留 FP32 和转换成 FP16。`1.0001` 转成 FP16 时会舍入，可以同时检查数值。以下路径以 torch_npu 仓库为起点，`../pytorch` 指同级的 PyTorch 源码。

## 进入上下文时设置策略

`../pytorch/torch/optim/_utils.py`

```python
    token = _preserve_state_dtype_on_load.set(preserve_dtype)
    try:
        yield
    finally:
        _preserve_state_dtype_on_load.reset(token)
```

用户进入 `with` 时保存选项，在退出时恢复原设置。中间的 `target.load_state_dict` 读取此选项。

## 加载状态时选定设备和 dtype

`../pytorch/torch/optim/optimizer.py`

```python
        else:
            if param.is_floating_point() and not _preserve_state_dtype_on_load.get():
                return value.to(dtype=param.dtype, device=param.device)
            return value.to(device=param.device)
```

`Optimizer.load_state_dict` 将检查点状态绑定到当前参数，对动量张量调用 `_process_value_according_to_param_policy`。True 时动量沿用原 FP32，False 时执行同设备 FP32 到 FP16 的转换。需要生成新张量时，`to` 进入 ATen 的 `_to_copy`。

## NPU 分配并写入 FP16 动量

`torch_npu/csrc/aten/common/ToKernelNpu.cpp`

```cpp
c10::TensorOptions options_ =
    c10::TensorOptions().dtype(dtype).layout(layout).device(device);

auto options = self.options().merge_in(options_);
```

`NPUNativeFunctions::_to_copy` 合并调用方指定的 dtype、layout 和 device。对本例的稠密动量，Preserve 路径按原尺寸与 stride 创建目标，再调用 `r.copy_(self, non_blocking)` 写入。返回的 FP16 张量成为 `target.state` 里的动量。

## NPU 改动范围

加载状态时使用共享的 `aten::_to_copy` 转换设备和 dtype。修改 `torch_npu/csrc/aten/npu_native_functions.yaml` 的 supported 项及 `torch_npu/csrc/aten/common/ToKernelNpu.cpp` 中的 `NPUNativeFunctions::_to_copy`。上下文管理器负责切换 PyTorch 策略，`copy_` 作为已有能力参与写入。
