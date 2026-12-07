# 普通事件的跨流记录与等待

## 用户怎么调用

生产流写入张量并记录事件。消费流等待同一个事件，再读取这个张量。

```python
import torch
import torch_npu

device = torch.device("npu:0")
producer = torch.Stream(device=device)
consumer = torch.Stream(device=device)
ready = torch.Event(device=device)

with producer:
    value = torch.full((4,), 3.0, device=device)
    ready.record(producer)

with consumer:
    ready.wait(consumer)
    result = value * 2

consumer.synchronize()
torch.testing.assert_close(result.cpu(), torch.full((4,), 6.0))
```

以下源码路径以 torch_npu 仓库为起点。NPU 源码摘自 `b7ca1c6`。

## 构造事件时选择 NPU 后端

`../pytorch/torch/csrc/Event.cpp`

```cpp
  auto device = r.deviceOptional(0);

  if (!device.has_value()) {
    device = at::Device(at::getAccelerator(false).value_or(at::kCPU));

// …

  new (&self->event) c10::Event(device->type(), flag);
```

`torch.Event(device=device)` 调用 `THPEvent_pynew`。Python 入口将 NPU 的设备类型和标志交给 `c10::Event`，由它选择后端。ACL 事件在随后首次 `record()` 时创建。

## 从 Python 入口传入生产流

`../pytorch/torch/csrc/Event.cpp`

```cpp
  if (!Py_IsNone(_stream)) {
    auto stream = reinterpret_cast<THPStream*>(_stream);
    self->event.record(c10::Stream::unpack3(
        stream->stream_id,
        static_cast<c10::DeviceIndex>(stream->device_index),
        static_cast<c10::DeviceType>(stream->device_type)));
```

`ready.record(producer)` 调用 `THPEvent_record`，还原生产流的 ID、设备编号和类型，传给 `c10::Event::record`。

## 通用事件选择 NPU guard

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
    backend_.record(&event_, stream, device_index_, flag_);
    was_marked_for_recording_ = true;
    device_index_ = stream.device_index();
```

`c10::Event::record` 直接调用 `InlineEvent::record`。这里把事件地址、生产流、设备编号和标志交给后端 guard，成功后保存流设备编号。

## 在生产流的设备创建事件并提交记录

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  aclrtEvent npu_event = static_cast<aclrtEvent>(*event);
  NPUStream npu_stream{stream};

  // Moves to stream's device to record
  const auto orig_device = getDevice();
  setDevice(stream.device());

  // Creates the event (lazily)
  if (!npu_event) {
    createEvent(&npu_event, flag);
  }
  NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::queue::LaunchRecordEventTask(npu_event, npu_stream, 0));
  ASCEND_LOGI(
      "Event: aclrtRecordEvent is successfully executed, stream=%p, event=%p", npu_stream.stream(false), npu_event);
  // Makes the void* point to the (possibly just allocated) NPU event
  *event = npu_event;

  // Resets device
  setDevice(orig_device);

// …

C10_REGISTER_GUARD_IMPL(PrivateUse1, NPUGuardImpl);
```

`PrivateUse1` 注册让上一层选中 `NPUGuardImpl::record`。它校验设备编号，切到生产流的设备，首次记录时创建 ACL 事件，把事件和生产流传给 `LaunchRecordEventTask`，随后将事件地址写回 `*event`。

## 按任务队列配置选择提交路径

`torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp`

```cpp
  EventTask recordTask(event);
  recordTask.LaunchRecordTask(npuStream, flags);

// …

      QueueParas params(eventType, sizeof(EventParas), &eventParam_);
      c10_npu::NPUEventManager::GetInstance().IncreaseUnrecordedCount(eventParam_.event);
      c10_npu::enCurrentNPUStream(&params);

// …

      NPU_CHECK_ERROR(aclrtRecordEvent(eventParam_.event, npuStream));

// …

  EventTask waitTask(event);
  waitTask.LaunchWaitTask(npuStream, flags);

// …

      QueueParas params(eventType, sizeof(EventParas), &eventParam_);
      c10_npu::NPUEventManager::GetInstance().IncreaseUnwaitedCount(eventParam_.event);
      c10_npu::enCurrentNPUStream(&params);

// …

      NPU_CHECK_ERROR(aclrtStreamWaitEvent(npuStream, eventParam_.event));
```

`LaunchRecordEventTask` 进入 `EventTask::LaunchRecordTask`，选择在生产流入队 `RECORD_EVENT` 或直接调 ACL。消费侧稍后调用 `LaunchWaitEventTask`，对应选择在消费流入队 `WAIT_EVENT` 或直接调 ACL。两种任务都携带同一个 ACL 事件。

## 从 Python 入口传入消费流

`../pytorch/torch/csrc/Event.cpp`

```cpp
    if (!Py_IsNone(_stream)) {
      auto stream = reinterpret_cast<THPStream*>(_stream);
      self->event.block(c10::Stream::unpack3(
          stream->stream_id,
          static_cast<c10::DeviceIndex>(stream->device_index),
          static_cast<c10::DeviceType>(stream->device_type)));
```

`ready.wait(consumer)` 调用 `THPEvent_wait`。Python 入口还原消费流并调用 `c10::Event::block`，后者将它传给 `InlineEvent::block`。

## 把已记录的事件交给消费流

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
    if (!event_)
      return;

    TORCH_CHECK(
        stream.device_type() == device_type_,
        "Event device type ",
        DeviceTypeName(device_type_),
        " does not match blocking stream's device type ",
        DeviceTypeName(stream.device_type()),
        ".");

    backend_.block(event_, stream);
```

`InlineEvent::block` 用已保存的 `event_` 分发到 `NPUGuardImpl::block`。没有底层事件时，通用层直接返回。

## 在消费流上提交等待

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
  aclrtEvent npu_event = static_cast<aclrtEvent>(event);
  NPUStream npu_stream{stream};
  // If using multiple task queues, it is necessary to ensure that the enqueued
  // record is dequeued before wait.
  c10_npu::NPUEventManager& mgr = c10_npu::NPUEventManager::GetInstance();
  while (c10_npu::option::OptionsManager::GetPerStreamQueue() && !mgr.IsEventRecorded(npu_event)) {
    std::this_thread::sleep_for(std::chrono::microseconds(10)); // 10 us
  }
  const auto orig_device = getDevice();
  setDevice(stream.device());
  NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::queue::LaunchWaitEventTask(npu_event, npu_stream, 0));
```

`NPUGuardImpl::block` 收到已有的 ACL 事件和消费流。每流独立队列下，它先等 record 出队提交，再通过 `LaunchWaitEventTask` 在消费流提交 wait。

## 队列消费者调用 ACL 建立两条流的依赖

`torch_npu/csrc/framework/OpParamMaker.cpp`

```cpp
  aclError ret = aclrtRecordEvent(cur_paras->event, stream);

// …

  aclError ret = aclrtStreamWaitEvent(stream, cur_paras->event);

// …

    {c10_npu::queue::RECORD_EVENT, RecordEventFunc},
    {c10_npu::queue::WAIT_EVENT, WaitEventFunc},
```

队列分支由 `RecordEventFunc` 和 `WaitEventFunc` 执行，与直提分支使用相同的 ACL 接口。生产流在写入之后记录事件，消费流的乘法排在等待之后。

## 事件对象析构时把句柄交给 NPU guard

`../pytorch/c10/core/impl/InlineEvent.h`

```cpp
  ~InlineEvent() noexcept {
    if (event_)
      backend_.destroyEvent(event_, device_index_);
  }
```

用户代码释放已记录的 `ready` 时，`InlineEvent` 的析构把原 ACL 事件和保存的设备编号交给 `NPUGuardImpl::destroyEvent`。

## 提交延迟销毁并按队列配置主动清理

`torch_npu/csrc/core/npu/impl/NPUGuardImpl.cpp`

```cpp
void NPUGuardImpl::destroyEvent(void* event, const c10::DeviceIndex device_index) const noexcept {
  if (!event) {
    return;
  }
  auto acl_event = static_cast<aclrtEvent>(event);
  // This function is called in ~WorkHCCL(), can not throw exception here,
  // otherwise it will cause coredump.
  try {
    NPU_CHECK_ERROR_WITHOUT_UCE(c10_npu::queue::LaunchLazyDestroyEventTask(acl_event, device_index));
    if (!c10_npu::acl::IsExistCreateEventExWithFlag() || c10_npu::option::OptionsManager::GetPerStreamQueue()) {
      c10_npu::NPUEventManager::GetInstance().QueryAndDestroyEvent();
    }
  } catch (const std::exception& e) {
    ASCEND_LOGE("destroyEvent failed: %s, event=%p", e.what(), acl_event);
    (void)aclrtDestroyEvent(acl_event);
  } catch (...) {
    ASCEND_LOGE("destroyEvent unknown error, event=%p", acl_event);
    (void)aclrtDestroyEvent(acl_event);
  }
  ASCEND_LOGI("Event: aclrtDestroyEvent is successfully executed, event=%p", acl_event);
}
```

`destroyEvent` 收到空句柄直接返回。提交销毁任务后，缺少 ACL 新建事件接口或开启每流独立队列时，立即调用 `QueryAndDestroyEvent` 检查可释放的事件。提交或清理抛异常时，两条 `catch` 记录错误并尝试直接调用 `aclrtDestroyEvent`，保证异常留在 `noexcept` 析构内部。

## 把销毁任务交给事件管理器

`torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp`

```cpp
void EventTask::LaunchLazyDestroyTask(c10::DeviceIndex device_index) {
  RECORD_FUNCTION(EventParas::EVENT_PARAS_MAP[LAZY_DESTROY_EVENT], std::vector<c10::IValue>({}));
  auto cur_stream = c10_npu::getCurrentNPUStream();
  if (!cur_stream.isSyncLaunchStream() && c10_npu::option::OptionsManager::GetTaskQueueEnable()) {

// …

    QueueParas params(LAZY_DESTROY_EVENT, sizeof(EventParas), &eventParam_);
    c10_npu::enCurrentNPUStream(&params, device_index);

// …

  } else {
    NPU_CHECK_ERROR(c10_npu::NPUEventManager::GetInstance().LazyDestroy(eventParam_.event), "aclrtDestroyEvent");
  }
}

// …

aclError LaunchLazyDestroyEventTask(aclrtEvent event, c10::DeviceIndex device_index) {
  EventTask lazyDestroyTask(event);

// …

  lazyDestroyTask.LaunchLazyDestroyTask(device_index);
  return ACL_ERROR_NONE;
}
```

`LaunchLazyDestroyEventTask` 把事件和设备编号传给 `LaunchLazyDestroyTask`。异步路径投递 `LAZY_DESTROY_EVENT`，同步直提路径直接调用 `NPUEventManager::LazyDestroy`。

## 异步销毁任务出队后交给事件管理器

`torch_npu/csrc/framework/OpParamMaker.cpp`

```cpp
int LazyDestroyEventFunc(c10_npu::queue::QueueParas* in, aclrtStream stream) {
  auto cur_paras = static_cast<c10_npu::queue::EventParas*>(in->paramVal);
  TORCH_NPU_DISPATCH_LOGD("LazyDestroyEventFunc Run, stream = %p, event = %p.", stream, cur_paras->event);
  aclError ret = c10_npu::NPUEventManager::GetInstance().LazyDestroy(cur_paras->event);

// …

    {c10_npu::queue::LAZY_DESTROY_EVENT, LazyDestroyEventFunc},
```

`LAZY_DESTROY_EVENT` 出队后，`LazyDestroyEventFunc` 取回事件并调用与直提路径共用的 `LazyDestroy`。

## 按运行时和待提交状态释放底层事件

`torch_npu/csrc/core/npu/NPUEventManager.cpp`

```cpp
aclError NPUEventManager::LazyDestroy(aclrtEvent npu_event) {
  if (c10_npu::acl::IsExistCreateEventExWithFlag() && !c10_npu::option::OptionsManager::GetPerStreamQueue() &&
      !IsIpcEvent(npu_event)) {
    int err = aclrtDestroyEvent(npu_event);
    if (err == ACL_ERROR_NONE) {
      ASCEND_LOGI("Event: aclrtDestroyEvent is successfully executed, event=%p", npu_event);
    } else {
      CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(err);
    }
    return err;
  }
  std::lock_guard<std::mutex> guard(event_queue_mutex_);
  npu_events_.push_back(npu_event);
  return ACL_ERROR_NONE;
}

// …

aclError NPUEventManager::QueryAndDestroyEvent() {
  std::lock_guard<std::mutex> guard(event_queue_mutex_);
  while (!npu_events_.empty()) {
    aclrtEvent event = npu_events_.front();
    if (c10_npu::option::OptionsManager::GetPerStreamQueue() || IsIpcEvent(event)) {
      if (!c10_npu::NPUEventManager::GetInstance().IsEventRecorded(event) ||
          !c10_npu::NPUEventManager::GetInstance().IsEventWaited(event)) {
        break;
      }
    } else {
      acl::aclrtEventRecordedStatus recordStatus = acl::ACL_EVENT_RECORDED_STATUS_NOT_READY;
      NPU_CHECK_ERROR(acl::AclQueryEventRecordedStatus(event, &recordStatus));
      if (recordStatus != acl::ACL_EVENT_RECORDED_STATUS_COMPLETE) {
        break;
      } else {
        acl::aclrtEventWaitStatus waitStatus = acl::ACL_EVENT_WAIT_STATUS_RESERVED;
        // if the event usage is unknown, ensure the event id not destroyed in
        // advance.
        NPU_CHECK_ERROR(acl::AclQueryEventWaitStatus(event, &waitStatus));
        if (waitStatus != acl::ACL_EVENT_WAIT_STATUS_COMPLETE) {
          break;
        }

// …

    }
    {
      thread_pool_->run(std::bind(&NPUEventManager::run, this, event));
    }

    npu_events_.pop_front();
  }
  return ACL_ERROR_NONE;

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

`LazyDestroy` 在有新建事件接口、未开启每流独立队列且事件为普通事件时直接销毁，其余加入待释放队列。`QueryAndDestroyEvent` 检查队头。每流独立队列或 IPC 事件等待 record/wait 出队，其他事件看 ACL 完成状态。满足条件才交给线程池，让 `run` 销毁底层事件并清理 IPC 登记。
