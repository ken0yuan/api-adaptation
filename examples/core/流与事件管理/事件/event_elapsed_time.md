# 测量两个已完成事件的间隔

## 用户怎么调用

在同一条 NPU 流上用两个开启计时的事件包住一段计算。等待结束事件完成后，通过 `elapsed_time()` 读取毫秒数。

```python
import torch
import torch_npu

device = torch.device("npu:0")
stream = torch.Stream(device=device)
x = torch.ones((512, 512), device=device)
start = torch.Event(device=device, enable_timing=True)
end = torch.Event(device=device, enable_timing=True)

with stream:
    start.record()
    result = x @ x
    end.record()

end.synchronize()
assert start.elapsed_time(end) > 0
```

以下路径以 torch_npu 仓库为起点。NPU 源码摘自 `b7ca1c6`。

## 构造计时事件时把标志传给通用层

`../pytorch/torch/csrc/Event.cpp`

```cpp
  const c10::EventFlag flag =
      (enable_timing ? c10::EventFlag::TIMING
                     : c10::EventFlag::PYTORCH_DEFAULT) |
      (blocking ? c10::EventFlag::BLOCKING : c10::EventFlag::PYTORCH_DEFAULT) |
      (interprocess ? c10::EventFlag::INTERPROCESS
                    : c10::EventFlag::PYTORCH_DEFAULT);

  new (&self->event) c10::Event(device->type(), flag);
```

`torch.Event(enable_timing=True)` 调用 `THPEvent_pynew`，将 `TIMING` 保存到 `c10::Event`。首次 `record()` 经 `InlineEvent::record` 把标志传给 `NPUGuardImpl::createEvent`。

## NPU guard 为计时事件选择 ACL 时间线标志

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  if (c10_npu::acl::IsExistCreateEventExWithFlag()) {
    // BACKEND_DEFAULT is a enable-timing flag
    flag_ = (flag == c10::EventFlag::BACKEND_DEFAULT) ? (ACL_EVENT_TIME_LINE | ACL_EVENT_SYNC) : ACL_EVENT_SYNC;
  } else {
    flag_ = (flag == c10::EventFlag::BACKEND_DEFAULT) ? ACL_EVENT_TIME_LINE : ACL_EVENT_DEFAULT;
  }
  ASCEND_LOGI("Event: Mapped ACL event flag = 0x%x", flag_);
  NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::acl::AclrtCreateEventWithFlag(acl_event, flag_));
```

`BACKEND_DEFAULT` 是 `TIMING` 的旧别名。当前实现按整个 flag 等值比较，为单独开启计时的事件加上 `ACL_EVENT_TIME_LINE`，再将 ACL 标志交给创建包装层。

## ACL 包装层根据运行时选择创建接口

`torch_npu/csrc/core/npu/interface/AclInterface.cpp`

```cpp
  if ((flag == ACL_EVENT_EXTERNAL) || (flag & ACL_EVENT_DEVICE_USE_ONLY) || (func_ex == nullptr)) {
    return func(event, flag);
  }
  return func_ex(event, flag);
```

`AclrtCreateEventWithFlag` 根据已加载的 ACL 接口和标志选择新旧创建函数。创建出的两个事件随后各自在流上记录。

## Python 计时入口传入另一个事件

`../pytorch/torch/csrc/Event.cpp`

```cpp
  TORCH_CHECK(
      Py_TYPE(_other) == THPEventClass,
      "expected other to be a torch.Event object");
  auto other = reinterpret_cast<THPEvent*>(_other);
  return PyFloat_FromDouble(self->event.elapsedTime(other->event));
```

`start.elapsed_time(end)` 触发 `THPEvent_elapsed_time`，校验 `end` 后将两个事件转给 `c10::Event::elapsedTime`，由它调用 `InlineEvent::elapsedTime`。

## 通用层校验两个事件都可以计时

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
    TORCH_CHECK_VALUE(
        (flag_ & EventFlag::TIMING) && (other.flag_ & EventFlag::TIMING),
        "Both events must be created with argument 'enable_timing=True'.");
    TORCH_CHECK_VALUE(
        was_marked_for_recording() && other.was_marked_for_recording(),
        "Both events must be recorded before calculating elapsed time.");
    // elapsedTime in MPS can wait event to be completed if event is not ready,
    // which is a little different from CUDA
    TORCH_CHECK(
        (query() && other.query()) || device_type_ == DeviceType::MPS,
        "Both events must be completed before calculating elapsed time.");

    return backend_.elapsedTime(event_, other.event_, device_index_);
```

通用层检查两个事件的设备类型、计时标志、记录状态和完成状态，随后把两个已有的 ACL 事件及起始事件设备编号传给 NPU guard。

## NPU guard 在事件设备读取毫秒数

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  int orig_device = -1;
  NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::GetDevice(&orig_device));
  NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::SetDevice(device_index));

  NPUStatus ret = c10_npu::emptyAllNPUStream();
  if (ret != NPU_STATUS_SUCCESS) {
    ASCEND_LOGE("Failed to empty NPU task queue, ret: %s", ret.c_str());
  }
  NPU_CHECK_ERROR(aclrtSynchronizeEvent(event1));
  ASCEND_LOGI("Event: aclrtSynchronizeEvent is successfully executed, event1=%p", event1);
  NPU_CHECK_ERROR(aclrtSynchronizeEvent(event2));

// …

  float time_ms = 0;
  // raise error if either event is recorded but not yet completed
  NPU_CHECK_ERROR(aclrtEventElapsedTime(&time_ms, event1, event2));
  NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::SetDevice(orig_device));
  return static_cast<double>(time_ms);
```

`NPUGuardImpl::elapsedTime` 切到起始事件的设备，排空任务提交队列并同步两个事件，再调用 `aclrtEventElapsedTime`。返回的毫秒数由 Python 入口转换为浮点数。
