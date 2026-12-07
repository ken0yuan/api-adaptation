# 用 IPC 句柄在另一进程打开事件

## 用户怎么调用

父进程在 NPU 流上记录事件并把句柄传给子进程。子进程从句柄打开该事件，在自己的流上等待它。

```python
import multiprocessing as mp

import torch
import torch_npu


def receive(handle):
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    ready = torch.Event.from_ipc_handle(device, handle)
    consumer = torch.Stream(device=device)
    ready.wait(consumer)
    consumer.synchronize()
    assert ready.query()


if __name__ == "__main__":
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    producer = torch.Stream(device=device)
    ready = torch.Event(device=device, interprocess=True)
    with producer:
        value = torch.ones(32, device=device)
        value.add_(1)
        ready.record(producer)

    handle = ready.ipc_handle()
    proc = mp.get_context("spawn").Process(target=receive, args=(handle,))
    proc.start()
    proc.join(90)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        raise TimeoutError("IPC event receiver did not finish")
    assert proc.exitcode == 0
```

以下源码路径以 torch_npu 仓库为起点。NPU 源码摘自 `b7ca1c6`。

## 构造通用事件时保留 IPC 标志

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

父进程构造 `torch.Event(device=device, interprocess=True)` 时，Python 入口把 `INTERPROCESS` 写入 `c10::Event` 的标志。`ready.record(producer)` 将同一个标志经 `InlineEvent::record` 传给 NPU guard。

## 只在 PyTorch 2.16 起声明通用事件的 IPC 接口

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.h`

```cpp
#include "torch_npu/csrc/_compat/version.h"

// …

#if TORCH_NPU_VERSION_GE(2, 16)
  std::string getEventIPCHandle(
      void** event,
      const c10::DeviceIndex device_index,
      const c10::EventFlag flag) const override;
  void reconstructEventFromIPCHandle(
      void** event,
      const c10::DeviceIndex device_index,
      const std::string& handle_string) const override;
#endif
```

上游的 `InlineEvent` 通过设备 guard 调用这两个 override。旧版头文件没有这两个虚函数，声明要和下面的定义使用同一个编译条件。

## 让两个 IPC 方法的定义与声明使用同一版本条件

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
#if TORCH_NPU_VERSION_GE(2, 16)
std::string NPUGuardImpl::getEventIPCHandle(
    void** event,
    const c10::DeviceIndex device_index,
    const c10::EventFlag flag) const {

// …

void NPUGuardImpl::reconstructEventFromIPCHandle(
    void** event,
    const c10::DeviceIndex device_index,
    const std::string& handle_string) const {

// …

}
#endif
```

源文件中的单个 `#if` 包住导出和导入的完整定义。后面的导出和导入小节展开各自的函数体。

## 首次记录时按 IPC 标志创建 ACL 事件

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  if (!npu_event) {
    createEvent(&npu_event, flag);
  }
  NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::queue::LaunchRecordEventTask(npu_event, npu_stream, 0));

// …

void NPUGuardImpl::createEvent(aclrtEvent* acl_event, const c10::EventFlag flag) const {
  auto flag_ = ACL_EVENT_DEFAULT;
#if TORCH_NPU_VERSION_GE(2, 16)
  if (flag & c10::EventFlag::INTERPROCESS) {
    // COMPAT(>= 2.16): generic torch.Event(interprocess=True) reaches this path.
    TORCH_CHECK(
        c10_npu::acl::IsSupportIpcEvent(false),
        "Parameter interprocess is not supported, please upgrade the HDK(driver) or CANN package.",
        PTA_ERROR(ErrCode::NOT_SUPPORT));
    TORCH_CHECK(
        !(flag & c10::EventFlag::TIMING),
        "Parameter interprocess cannot be specified together with enable_timing.",
        PTA_ERROR(ErrCode::NOT_SUPPORT));
    NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::acl::AclrtCreateEventWithFlag(acl_event, ACL_EVENT_IPC));
    ASCEND_LOGI("Event: aclrtCreateEventWithFlag(ACL_EVENT_IPC) is successfully executed, event=%p", *acl_event);
    return;
  }
#endif
```

`NPUGuardImpl::record` 首次执行时调用 `createEvent`。整个 `INTERPROCESS` 判断和创建分支也放在 `TORCH_NPU_VERSION_GE(2, 16)` 内，旧版编译器只看到条件块之后的普通创建路径。IPC 分支检查运行时能力和计时标志，再创建 `ACL_EVENT_IPC` 供记录和导出。

## Python 导出入口将返回值转为 bytes

`../pytorch/torch/csrc/Event.cpp`

```cpp
  auto handle = self->event.ipcHandle();
  return PyBytes_FromStringAndSize(
      handle.c_str(), static_cast<Py_ssize_t>(handle.size()));
```

`ready.ipc_handle()` 进入 `THPEvent_ipc_handle`，通过 `c10::Event::ipcHandle` 调用 `InlineEvent::ipcHandle`。调用返回后，Python 按明确长度生成 `bytes`。

## 通用层选择导出设备并调用 NPU guard

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
  std::string ipcHandle() {
    TORCH_CHECK(flag_ & EventFlag::INTERPROCESS, "Event is not an IPC event.");
    TORCH_CHECK(
        !was_imported_from_ipc_,
        "Cannot get IPC handle for an imported event.");
    // See Note [Event Semantics]: event_ may be lazily initialized on the
    // current device if record() was never called.
    if (device_index_ == -1) {
      device_index_ = backend_.getDevice().index();
    }
    return backend_.getEventIPCHandle(&event_, device_index_, flag_);
```

上一步的 `InlineEvent::ipcHandle` 检查事件标志和来源。若尚未记录，先取当前设备编号，再把事件、设备编号和标志交给 `NPUGuardImpl::getEventIPCHandle`。

## 把 ACL 事件句柄写成字节串

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  c10_npu::NPUGuard guard(device_index);
  aclrtEvent npu_event = static_cast<aclrtEvent>(*event);
  if (!npu_event) {
    createEvent(&npu_event, flag);
    *event = npu_event;
  }
  aclrtIpcEventHandle handle{};
  NPU_CHECK_ERROR(c10_npu::acl::AclIpcGetEventHandle(npu_event, &handle));
  ASCEND_LOGI("Event: aclrtIpcGetEventHandle is successfully executed, event=%p", npu_event);
  return std::string(reinterpret_cast<const char*>(&handle), sizeof(handle));
```

导出 guard 在指定设备复用或创建 ACL 事件。`AclIpcGetEventHandle` 填入结构体，guard 按 `sizeof(handle)` 返回原始字节。父进程把 Python 包装得到的 `handle` 通过 `Process(..., args=(handle,))` 交给子进程。

## 子进程用设备和收到的字节构造通用事件

`../pytorch/torch/csrc/Event.cpp`

```cpp
  at::Device device = r.device(0);
  std::string handle_string = r.string(1);

// …

  new (&self->event) c10::Event(device, handle_string);
  return static_cast<PyObject*>(ptr.release());
```

`torch.Event.from_ipc_handle(device, handle)` 解析设备和原始字节，校验设备类型，再调用 `c10::Event(device, handle_string)`。构造函数把设备编号和句柄传给 `InlineEvent::reconstructFromIPCHandle`。

## 通用层将句柄交给子进程的 NPU guard

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
    device_index_ =
        device_index == -1 ? backend_.getDevice().index() : device_index;
    backend_.reconstructEventFromIPCHandle(
        &event_, device_index_, handle_string);
    was_imported_from_ipc_ = true;
```

`InlineEvent::reconstructFromIPCHandle` 选定目标设备编号，把原字节交给 `NPUGuardImpl::reconstructEventFromIPCHandle`，打开成功后标记事件来自 IPC。

## 解码句柄并登记导入的 ACL 事件

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  TORCH_CHECK(
      handle_string.size() == sizeof(aclrtIpcEventHandle),
      "aclrtIpcEventHandle expects byte-like object of size ",
      sizeof(aclrtIpcEventHandle),
      ", but got ",
      handle_string.size(),
      PTA_ERROR(ErrCode::PARAM));
  TORCH_CHECK(
      c10_npu::acl::IsSupportIpcEvent(false),
      "The from_ipc_handle method is not supported, please upgrade the HDK(driver) or CANN package.",
      PTA_ERROR(ErrCode::NOT_SUPPORT));
  aclrtIpcEventHandle handle{};
  std::memcpy(&handle, handle_string.data(), sizeof(handle));
  c10_npu::NPUGuard guard(device_index);
  aclrtEvent npu_event = nullptr;
  NPU_CHECK_ERROR(c10_npu::acl::AclIpcOpenEventHandle(handle, &npu_event));
  *event = npu_event;
  c10_npu::NPUEventManager::GetInstance().AddIpcEvent(npu_event);
```

NPU guard 校验 `sizeof(aclrtIpcEventHandle)` 和运行时能力，再将字节复制回 ACL 结构体。`AclIpcOpenEventHandle` 在目标设备上打开事件，guard 写入 `*event` 并登记。子进程的 `ready.wait(consumer)` 用这个 ACL 事件继续走 `InlineEvent::block → NPUGuardImpl::block → LaunchWaitEventTask`。

## 导入事件析构时复用普通事件的释放入口

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
  ~InlineEvent() noexcept {
    if (event_)
      backend_.destroyEvent(event_, device_index_);
  }
```

子进程退出 `receive` 后，通用事件析构把本地 ACL 句柄和导入设备编号传给 `NPUGuardImpl::destroyEvent`。guard 的主动清理条件、`noexcept` 异常处理和任务出队见 `event_record.md` 的析构段。父进程将原始事件保留至子进程结束。

## 等待导入事件的任务出队后再移除登记

`torch_npu/csrc/core/npu/NPUEventManager.cpp`

```cpp
aclError NPUEventManager::QueryAndDestroyEvent() {
  std::lock_guard<std::mutex> guard(event_queue_mutex_);
  while (!npu_events_.empty()) {
    aclrtEvent event = npu_events_.front();
    if (c10_npu::option::OptionsManager::GetPerStreamQueue() || IsIpcEvent(event)) {
      if (!c10_npu::NPUEventManager::GetInstance().IsEventRecorded(event) ||
          !c10_npu::NPUEventManager::GetInstance().IsEventWaited(event)) {
        break;
      }

// …

  int err = aclrtDestroyEvent(event);
  if (err != ACL_ERROR_NONE) {
    CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(err);
    C10_NPU_SHOW_ERR_MSG();
    return;
  }
  ASCEND_LOGI("Event: aclrtDestroyEvent is successfully executed, event=%p", event);
  RemoveIpcEvent(event);
```

导入时 `AddIpcEvent` 登记的事件在 `LazyDestroy` 中保留到待释放队列。`QueryAndDestroyEvent` 检查该事件的 record 和 wait 已出队才安排销毁，`run` 成功释放后再用 `RemoveIpcEvent` 清除登记。
