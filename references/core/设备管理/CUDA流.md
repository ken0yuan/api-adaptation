# CUDA 流与事件

分类：Core → 设备管理 → CUDA流。这里收录流和事件的适配入口，适用于创建或包装流、记录事件、建立跨流依赖、查询完成状态和同步等用法。

## 1. NPU 同类实现在哪里

下列路径相对 torch_npu 仓库。根据要补的功能选入口。

| 要解决的问题 | 先读哪处代码 | 这层负责什么 |
| --- | --- | --- |
| NPU 已有对应接口，迁移后的 CUDA 名称却不可用 | `torch_npu/contrib/transfer_to_npu.py` | 核对 `torch.cuda` 和 `torch.cuda.streams` 两种访问路径映射到的模块，以及 NPU 模块实际导出的名字。 |
| 为流或事件补一个 Python 方法 | `torch_npu/npu/streams.py` | 参考相邻的 `Stream`、`Event` 方法，沿用参数、返回值和默认流约定。已有操作可以组合时，在这一层完成。 |
| Python 已收到正确的流，记录、等待或同步仍有偏差 | `torch_npu/csrc/npu/{Stream,Event}.cpp`，再看 `torch_npu/csrc/core/npu/{NPUStream,NPUEvent}.cpp` | 绑定层把 Python 对象还原为设备流；核心实现负责在指定流上执行操作。若问题只发生在任务提交时，再查 `torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp`。 |

### 普通 Event 怎样建立跨流依赖

从 `consumer.wait_stream(producer)` 看，两条流传给不同的操作：`producer.record_event()` 返回事件，`consumer.wait_event(event)` 在消费流上使用**同一个事件**。事件标记的是记录前已提交到生产流的工作。下面用默认参数创建的普通 Event 说明这条链路。事件侧的实现见[普通事件的跨流记录与等待](../流与事件管理/事件.md#普通事件的跨流记录与等待)。[从 PyTorch 入口到 ACL 的调用示例](../../../examples/core/设备管理/CUDA流/wait_stream.md)

1. **Python 选流。** 在 `torch_npu/npu/streams.py`，`Stream.record_event` 创建或复用事件，显式调用 `event.record(self)`；`Stream.wait_event` 调用 `event.wait(self)`。单独调用 `Event.record()` 或 `Event.wait()` 时，只有参数是 `None` 才取当前流。`torch_npu/npu/utils.py` 的 `current_stream` 初始化运行环境，从 `_npu_getCurrentStream` 取得流 ID、设备索引、设备类型，再用这三个值构造 Stream。显式传入生产流或消费流时直接使用该对象，即使另外一条流正处于上下文中。
2. **从 Python 进入 C++。** `Event` 继承 `torch_npu._C._NPUEventBase`。`super().record(stream)` 和 `super().wait(stream)` 分别进入 `torch_npu/csrc/npu/Event.cpp` 的 `THNPEvent_record`、`THNPEvent_wait`。两处都用 `THPStream_Check` 检查流对象，用 `c10::Stream::unpack3` 从上述三个字段还原流，再释放 GIL。此时 Python 的 `self` 对应持有 `npu_event` 的绑定对象。
3. **record 创建并登记记录点。** 在 `torch_npu/csrc/core/npu/NPUEvent.cpp`，`NPUEvent::record` 首次记录普通事件时调用 `createEvent(stream.device_index())` 分配 ACL 事件句柄，随后检查记录流的设备是否与事件一致。它将**事件句柄和生产流**传给 `LaunchRecordEventTask`。`was_recorded_` 标记已提交记录；要知道设备有没有执行到该记录点，仍需查询事件的完成状态。
4. **wait 插入设备依赖。** 同文件的 `NPUEvent::block` 对还没有创建句柄的普通事件直接返回；已有句柄时，切到消费流的设备，将**消费流和同一事件**交给等待任务。在逐流任务队列模式下，先确认 record 任务已出队，避免 wait 抢先提交。这项检查保证主机侧提交顺序；设备上消费流后续工作的等待由 ACL 执行。

**最后落在哪两行？** 对普通事件，`torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp` 的 `EventTask::LaunchRecordTask`、`LaunchWaitTask` 在直发分支调用下面的 ACL 接口；启用任务队列且使用非同步提交流时，则投递 `RECORD_EVENT`、`WAIT_EVENT`。出队实现在 `torch_npu/csrc/framework/OpParamMaker.cpp`，两处关键语句如下（分别取自对应函数）：

```cpp
// RecordEventFunc：stream 是生产流，在这条流记录 event。
aclError ret = aclrtRecordEvent(cur_paras->event, stream);
```

```cpp
// WaitEventFunc：stream 是消费流，让这条流的后续操作等待同一个 event。
aclError ret = aclrtStreamWaitEvent(stream, cur_paras->event);
```

**改哪里取决于哪一层先出错。** 仅省略参数时选错流，先查 Python 的 `current_stream()` 分支；显式传流仍出错，核对绑定还原的流 ID 和设备；直发正常而任务队列模式失败，再查入队类型、出队时收到的流和事件句柄。若用法是图捕获中的原生 `external=True` 事件，另查 `NPUEvent.cpp` 中带 capture flag 的记录与等待分支。外部流上使用普通事件和创建外部事件是两种可分别验证的场景。

## 2. CUDA 源码去哪里查

以下路径相对目标版本的 PyTorch 源码仓。按所查问题选目录或代表文件即可。

| 想查什么 | CUDA 参考位置 |
| --- | --- |
| Python 对外用法、参数和返回值 | `torch/cuda/streams.py` |
| Python 对象怎样连接到底层流和事件 | `torch/csrc/cuda/Stream.cpp`、`torch/csrc/cuda/Event.cpp` |
| 流的设备归属、流池与同步；事件的记录与等待 | 流看 `c10/cuda/CUDAStream.h` 和 `CUDAStream.cpp`；事件看 `aten/src/ATen/cuda/CUDAEvent.h`。 |

## 3. 哪些场景容易漏

- **显式流与默认值。** 区分“省略参数时用当前流”和“在指定的流对象上操作”。例如调用 `producer.record_event()` 时即使当前流是另一条流，事件也应记录在 producer 上；显式传入事件时，返回的应是同一个事件对象。
- **生产者与消费者。** 在生产流写数据，在消费流登记等待后立即提交依赖该数据的计算，最后核对消费结果。若依赖建立前已做全设备同步，即使等待方向写反，用例也可能通过。支持外部流的接口要交换两条流的角色，分别走到记录和等待路径。
- **捕获与后续使用。** 若改动涉及外部流或图捕获，覆盖普通执行、捕获和重放。分配器会依据当前流的捕获状态选内存池；一次即时计算正确，仍可能在重放时读到错误数据。回归可参考 `test/npu/test_stream.py` 中的 `test_external_stream_capture_allocates_into_graph_pool`。
- **资源生命周期。** 外部流的原始句柄由创建方管理。登记过 `record_stream` 的张量或异步拷贝使用的 pinned host buffer 在释放时仍可能记录事件，安排销毁顺序时要让句柄覆盖这段使用期。

外部流的历史修复可查 torch_npu 提交 `5e2d23f745`：它同时处理了事件层和任务提交层对外部流的限制。双向等待的回归用例是 `test_external_stream_event_record_and_block`。以上源码位置按 torch_npu `54eefd2e180d`、PyTorch `0eec811d58bc` 核对。
