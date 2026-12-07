# `torch.optim.AdamW.step` 的标量学习率 fused 分支

## 用一次 step 验证参数和状态

用户代码

```python
import torch
import torch_npu

p = torch.nn.Parameter(torch.tensor([1.0], device="npu"))
opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.0, fused=True)
p.grad = torch.ones_like(p)
opt.step()
torch.testing.assert_close(p.detach().cpu(), torch.tensor([0.9]))
assert opt.state[p]["step"].item() == 1
```

正梯度使参数减小。检查步数可以区分训练状态的递增与设备算子接收的计数。以下路径以 torch_npu 仓库为起点，`../pytorch` 指同级的 PyTorch 源码仓库。源码块节选自相应函数。

## AdamW 构造时开启解耦权重衰减

`../pytorch/torch/optim/adamw.py`

```python
class AdamW(Adam):
    def __init__(
        self,
        params: ParamsT,
        lr: float | Tensor = 1e-3,
        betas: tuple[float | Tensor, float | Tensor] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        *,
        maximize: bool = False,
        foreach: bool | None = None,
        capturable: bool = False,
        differentiable: bool = False,
        fused: bool | None = None,
    ) -> None:
        super().__init__(
            params,
            lr,
            betas,
            eps,
            weight_decay,
            amsgrad,
            foreach=foreach,
            maximize=maximize,
            capturable=capturable,
            differentiable=differentiable,
            fused=fused,
            decoupled_weight_decay=True,
        )
```

用户构造 AdamW 时，父类 Adam 把 fused 和 decoupled_weight_decay 存入参数组。调用 opt.step() 进入继承的 Adam.step。

## step 将这组参数、梯度和状态传给 adam

`../pytorch/torch/optim/adam.py`

```python
            adam(
                params_with_grad,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                state_steps,
                amsgrad=group["amsgrad"],
                has_complex=has_complex,
                beta1=beta1,
                beta2=beta2,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=group["maximize"],
                foreach=group["foreach"],
                capturable=group["capturable"],
                differentiable=group["differentiable"],
                fused=group["fused"],
                grad_scale=getattr(self, "grad_scale", None),
                found_inf=getattr(self, "found_inf", None),
                decoupled_weight_decay=group["decoupled_weight_decay"],
            )
```

Adam.step 已经初始化每个带梯度参数的一阶矩、二阶矩和步数。这里把同一组的列表及两个选择开关交给函数 adam。

## adam 选中 fused 函数，后者按设备调用原地算子

`../pytorch/torch/optim/adam.py`

```python
    if fused and not torch.jit.is_scripting():
        func = _fused_adam
    elif foreach and not torch.jit.is_scripting():
        func = _multi_tensor_adam
    else:
        func = _single_tensor_adam

    func(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_exp_avg_sqs,
        state_steps,
        amsgrad=amsgrad,
        has_complex=has_complex,
        beta1=beta1,
        beta2=beta2,
        lr=lr,
        weight_decay=weight_decay,
        eps=eps,
        maximize=maximize,
        capturable=capturable,
        differentiable=differentiable,
        grad_scale=grad_scale,
        found_inf=found_inf,
        decoupled_weight_decay=decoupled_weight_decay,
    )
```

在同一文件的 `_fused_adam` 中，按设备、dtype 分组后执行下面的调用。

```python
        torch._foreach_add_(device_state_steps, 1)
        func = torch._fused_adam_ if not decoupled_weight_decay else torch._fused_adamw_
        # pyrefly: ignore [no-matching-overload]
        func(
            device_params,
            device_grads,
            device_exp_avgs,
            device_exp_avg_sqs,
            device_max_exp_avg_sqs,  # type: ignore[arg-type]
            device_state_steps,
            amsgrad=amsgrad,
            lr=lr,  # type: ignore[arg-type]
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            eps=eps,
            maximize=maximize,
            grad_scale=device_grad_scale,
            found_inf=device_found_inf,
        )
```

同一设备的步数先加一。由于 AdamW 参数组已开启解耦衰减，这里的 `func` 指向 `torch._fused_adamw_`。NPU 参数使分派器查找 PrivateUse1 实现。

## 生成器把原地 schema 接到 op-api

`third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml`

```yaml
  - func: _fused_adamw_(Tensor(a!)[] self, Tensor(b!)[] grads, Tensor(c!)[] exp_avgs, Tensor(d!)[] exp_avg_sqs, Tensor(e!)[] max_exp_avg_sqs, Tensor[] state_steps, *, float lr, float beta1, float beta2, float weight_decay, float eps, bool amsgrad, bool maximize, Tensor? grad_scale=None, Tensor? found_inf=None) -> ()
    op_api: all_version
```

这条记录让代码生成阶段为标量学习率重载产生注册入口。修改适配时从这条 YAML 和手写内核入手。

## PrivateUse1 的注册入口接住调度

`torch_npu/csrc/aten/RegisterNPU.cpp`

```cpp
m.impl("_fused_adamw_",
TORCH_FN(wrapper_NPU___fused_adamw_));

// wrapper_NPU___fused_adamw_ 内
    return op_plugin::_fused_adamw_(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf);
```

加载动态库时注册 wrapper_NPU___fused_adamw_。运行时分派命中 wrapper，完成公共设备校验后，wrapper 调用 op_plugin::_fused_adamw_，传入原调用持有的张量列表。

## 生成的 op-plugin 接口把列表转给 NPU 实现

`third_party/op-plugin/op_plugin/OpInterface_9.cpp`

```cpp
return op_api::_fused_adamw_(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, lr, beta1, beta2, weight_decay, eps, amsgrad, maximize, grad_scale, found_inf);
```

接口先检查各输入是否是支持的基础格式，再将同一批引用传给 op_api 命名空间的实现。生成分片的编号随算子集合变化，可以用函数名定位。

## 逐参数调用 ACL，原地写回参数与两个矩

`third_party/op-plugin/op_plugin/ops/opapi/FusedAdamWKernelNpuOpApi.cpp`

```cpp
for (size_t i = 0; i < self.size(); i++) {
        auto step = state_steps[i].sub(1);
        // max_exp_avg_sqs is optional when amsgrad is false
        if (max_exp_avg_sqs.size() == 0) {
            c10::optional<at::Tensor> null_max_exp;
            EXEC_NPU_CMD(aclnnApplyAdamWV2, self[i], exp_avgs[i], exp_avg_sqs[i], null_max_exp, grads[i],
                step, lr_cast, beta1_cast, beta2_cast, weight_decay_cast, eps_cast, amsgrad, maximize);
        } else {
            EXEC_NPU_CMD(aclnnApplyAdamWV2, self[i], exp_avgs[i], exp_avg_sqs[i], max_exp_avg_sqs[i], grads[i],
                step, lr_cast, beta1_cast, beta2_cast, weight_decay_cast, eps_cast, amsgrad, maximize);
        }
    }
```

入口先检查列表长度，并将五个浮点超参数转为 float。这里用 sub(1) 产生设备算子需要的步数，保留优化器已递增的计数。关闭 AMSGrad 时传空 optional，开启时传同一索引的最大二阶矩。ACL 直接更新这些张量，step 返回后用户读到同一份参数和状态。

## NPU 改动范围

修改 `third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml` 的 `_fused_adamw_` 登记及 `third_party/op-plugin/op_plugin/ops/opapi/FusedAdamWKernelNpuOpApi.cpp`。同一次调用的步数更新沿用已有算子。
