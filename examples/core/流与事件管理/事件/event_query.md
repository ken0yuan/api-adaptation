# 读取事件状态与等待完成

## 用户怎么调用

用 `query()` 检查尚未记录的事件。记录后，用 `synchronize()` 等待事件完成，再用 `query()` 确认完成。

```python
import torch
import torch_npu

device = torch.device("npu:0")
stream = torch.Stream(device=device)
done = torch.Event(device=device)
assert done.query()

with stream:
    value = torch.ones(4, device=device)
    value.add_(1)
    done.record()

done.synchronize()
assert done.query()
```

以下路径以 torch_npu 仓库为起点。NPU 源码摘自 `b7ca1c6`。

## Python 入口把查询和同步交给通用事件

`../pytorch/torch/csrc/Event.cpp`

```cpp
  return PyBool_FromLong(self->event.query());

// …

    pybind11::gil_scoped_release no_gil{};
    auto self = reinterpret_cast<THPEvent*>(_self);
    self->event.synchronize();
```

`done.query()` 调用 `THPEvent_query`，把 `c10::Event::query` 的结果转换为 Python 布尔值。`done.synchronize()` 调用 `THPEvent_synchronize`，释放 GIL 后调用 `c10::Event::synchronize`。两者都继续转给 `InlineEvent`。

## 通用层先处理尚未分配的底层事件

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
  bool query() const {
    // See Note [Event Semantics]
    if (!event_)
      return true;
    return backend_.queryEvent(event_);

// …

  void synchronize() const {
    // See Note [Event Semantics]
    if (!event_)
      return;
    backend_.synchronizeEvent(event_);
```

首个 `done.query()` 直接返回 `True`，因为还没有底层事件。同样，未记录时 `synchronize()` 可直接返回。`done.record()` 创建了底层 ACL 事件后，通用层把这个事件交给 `PrivateUse1` 的 `NPUGuardImpl`。

## 查询先查 record 是否出队，再读设备状态

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  if (c10_npu::option::OptionsManager::GetTaskQueueEnable() != 0 &&
      !c10_npu::NPUEventManager::GetInstance().IsEventRecorded(npu_event)) {
    return false;
  }
  acl::aclrtEventRecordedStatus status = acl::ACL_EVENT_RECORDED_STATUS_NOT_READY;
  NPU_CHECK_ERROR_WITHOUT_UCE(acl::AclQueryEventRecordedStatus(npu_event, &status));
  return (status == acl::ACL_EVENT_RECORDED_STATUS_COMPLETE);
```

`NPUGuardImpl::queryEvent` 从 `NPUEventManager` 查到 record 仍在任务队列时立即返回 `false`。否则经 `AclQueryEventRecordedStatus` 读取设备记录状态，仅在 `COMPLETE` 时返回真。队列状态沿用 record 路径的待提交计数。

## 同步等 record 提交后再阻塞主机

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  if (c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
    c10_npu::NPUEventManager& mgr = c10_npu::NPUEventManager::GetInstance();
    while (!mgr.IsEventRecorded(npu_event)) {
    }
  }

  NPU_CHECK_ERROR_WITHOUT_UCE(aclrtSynchronizeEvent(npu_event));
```

`NPUGuardImpl::synchronizeEvent` 读同一份待提交状态，等 record 出队后调用 `aclrtSynchronizeEvent`。同步返回后，该事件的 `query()` 应为 `True`。
