# 从 `torch.cuda.Stream.wait_stream` 到 NPU 运行时

以 torch_npu `54eefd2e180d` 的普通事件为例。下面从用户调用开始，依次看四个交接点：谁替换了公开入口，哪条流记录事件，哪个 C++ 方法接到这条流，以及运行时把等待放到哪里。源码路径相对 torch_npu 仓库。

**在 .2.2 上找源码。** 源码根目录是 `/home/workspace-ycy/SKILLS/AI_LOOP/data/source_code/torch_npu`，下文每个 `文件:行号` 都相对这个目录。以下命令可直接查看本文引用的两行方法绑定，即使工作树后来切换了版本也能定位：

```bash
git -C /home/workspace-ycy/SKILLS/AI_LOOP/data/source_code/torch_npu show 54eefd2e180ded49ec75ea72de8e1e243caf22cd:torch_npu/csrc/npu/Event.cpp | nl -ba | sed -n '255,264p'
```

## 1. 用户从 PyTorch 入口创建两条流

```python
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu

producer = torch.cuda.Stream()
consumer = torch.cuda.Stream()
assert torch.cuda.Stream is torch_npu.npu.Stream

with torch.cuda.stream(producer):
    x = torch.arange(64, dtype=torch.int32, device=producer.device)
    y = x + 3
consumer.wait_stream(producer)
with torch.cuda.stream(consumer):
    z = y * 2
consumer.synchronize()
assert torch.equal(z.cpu(), (torch.arange(64, dtype=torch.int32) + 3) * 2)
```

这里有两个不同的动作。导入迁移模块时，`torch.cuda.Stream` 绑定到 NPU 的类；稍后执行 `consumer.wait_stream(producer)` 时，Python 在 **consumer 实例的类**上查找方法。此时 producer 已提交加法，consumer 随后提交的乘法要读加法的结果。

在 Ascend 910B4 上分别以 `TASK_QUEUE_ENABLE=0` 和 `1` 运行这段调用，消费结果均符合预期。对该行使用 Python 调用跟踪，两次都观察到 `Stream.wait_stream → Stream.record_event → Event.record → Stream.wait_event → Event.wait`。下文的原生绑定和 ACL 路径依据同版本源码核对。

## 2. transfer 怎样把两个 Stream 入口接到 NPU

**文件：`torch_npu/contrib/transfer_to_npu.py`、`torch_npu/_init/patches/monkey_patches.py`、`torch_npu/npu/__init__.py`。**

导入 `transfer_to_npu` 会执行模块末尾的 `_init()`，其中调用 `_patch_cuda()`。补丁表里与本例相关的是这两项：

源码位置：模块启动 [torch_npu/contrib/transfer_to_npu.py:744](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/contrib/transfer_to_npu.py#L744) → 调用补丁 [torch_npu/contrib/transfer_to_npu.py:570](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/contrib/transfer_to_npu.py#L570) → 补丁表两项 [torch_npu/contrib/transfer_to_npu.py:448](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/contrib/transfer_to_npu.py#L448)、[torch_npu/contrib/transfer_to_npu.py:455](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/contrib/transfer_to_npu.py#L455)。

```python
['cuda', torch_npu.npu],
['cuda.streams', torch_npu.npu.streams],
```

`torch_npu.npu` 从 `.streams` 导出 `Stream` 和 `Event`。`_apply_patches` 找到已存在的目标模块后，对有 `__all__` 的补丁模块逐名赋值：

源码位置：导出 [torch_npu/npu/__init__.py:174](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/npu/__init__.py#L174)；逐名赋值从 [torch_npu/_init/patches/monkey_patches.py:53](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/_init/patches/monkey_patches.py#L53) 开始。

```python
dest_module = getattr(dest_module, last_module_level)
for attr in patch.__all__:
    setattr(dest_module, attr, getattr(patch, attr))
```

第一项使 `torch.cuda.Stream` 指向 NPU 类，第二项处理 `torch.cuda.streams.Stream`。两种拼法都要检查。接下来构造的对象属于 `torch_npu.npu.streams.Stream`；该类继承 `_NPUStreamBase`，底层流对象的构造见 `torch_npu/csrc/npu/Stream.cpp` 的 `THNPStream_pynew`。

NPU 流构造入口：[torch_npu/csrc/npu/Stream.cpp:16](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Stream.cpp#L16)。

## 3. Stream 展开成一次 record、一次 wait

**文件：`torch_npu/npu/streams.py`。** 三个方法都属于 `Stream`。按上面那行调用代入，`wait_stream` 中的 `self` 是 consumer，形参 `stream` 是 producer。Python 先求内层参数，再调用外层方法：

下面节选来自同一文件的三处：`wait_stream` [torch_npu/npu/streams.py:42](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/npu/streams.py#L42)、`record_event` [torch_npu/npu/streams.py:56](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/npu/streams.py#L56)、`wait_event` [torch_npu/npu/streams.py:28](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/npu/streams.py#L28)。

```python
def wait_stream(self, stream):
    self.wait_event(stream.record_event())

def record_event(self, event=None):  # 此次 self 是 producer
    if event is None:
        event = Event()
    event.record(self)
    return event

def wait_event(self, event):        # 此次 self 是 consumer
    event.wait(self)
```

由此得到 `event.record(producer)` 和 `event.wait(consumer)`。两个方法操作的是**同一个事件对象**。若在迁移封装里悄悄换成当前流，或在等待侧另建事件，这条依赖就变了。

## 4. Event 的 Python 方法怎样绑定到 C++

**文件：`torch_npu/npu/streams.py` → `torch_npu/csrc/InitNpuBindings.cpp` → `torch_npu/csrc/npu/Event.cpp`。**

Python 端的位置：类继承 [torch_npu/npu/streams.py:169](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/npu/streams.py#L169)；两处 `super` 调用分别在 [torch_npu/npu/streams.py:226](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/npu/streams.py#L226) 和 [torch_npu/npu/streams.py:236](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/npu/streams.py#L236)。

```python
class Event(torch_npu._C._NPUEventBase):
    # 节选：用户单独调用 record() 或 wait() 才走省略参数的分支。
    def record(self, stream=None):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        super(Event, self).record(stream)

    def wait(self, stream=None):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        super(Event, self).wait(stream)
```

**绑定只在扩展初始化时注册一次。** 初始化入口调用 `THNPEvent_init(module)`（[torch_npu/csrc/InitNpuBindings.cpp:262](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/InitNpuBindings.cpp#L262)）；`THNPEvent_init` 的定义在 [torch_npu/csrc/npu/Event.cpp:311](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L311)，把类型以 `_NPUEventBase` 名称挂到模块上的语句在 [torch_npu/csrc/npu/Event.cpp:320](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L320)。类型的 `tp_methods` 在 [torch_npu/csrc/npu/Event.cpp:298](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L298) 指向方法表。

**下面两行的原文就在** [torch_npu/csrc/npu/Event.cpp:260](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L260) 和 [torch_npu/csrc/npu/Event.cpp:261](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L261)：

```cpp
{(char*)"record", (PyCFunction)THNPEvent_record, METH_O, nullptr},
{(char*)"wait", (PyCFunction)THNPEvent_wait, METH_O, nullptr},
```

`METH_O` 表示接收一个位置参数，这里就是前面选好的流。两个入口都检查 `THPStream_Check(_stream)`，用 `c10::Stream::unpack3` 从 Python 流对象的 `stream_id`、`device_index`、`device_type` 还原 NPU 流，释放 GIL 后分别调用：

record 入口 [torch_npu/csrc/npu/Event.cpp:149](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L149) → C++ 调用 [torch_npu/csrc/npu/Event.cpp:162](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L162)。wait 入口 [torch_npu/csrc/npu/Event.cpp:169](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L169) → C++ 调用 [torch_npu/csrc/npu/Event.cpp:182](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/npu/Event.cpp#L182)。

```cpp
// THNPEvent_record，npu_stream 此时是生产流
self->npu_event.record(npu_stream);
// THNPEvent_wait，npu_stream 此时是消费流
self->npu_event.block(npu_stream);
```

这条 Event 路径走的是 **Python 扩展方法表 → C++ 成员函数**。无需新增 ATen 算子、schema 或内核注册；入口里的 `x + 3` 和 `y * 2` 才是依赖这次排序的张量算子。

## 5. C++ 怎样把依赖提交给设备

| 顺序 | 文件与实现 | 传给下一层的内容 |
| --- | --- | --- |
| ① 记录 | 记录 [torch_npu/csrc/core/npu/NPUEvent.cpp:154](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/NPUEvent.cpp#L154)；创建句柄 [torch_npu/csrc/core/npu/NPUEvent.cpp:477](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/NPUEvent.cpp#L477)；普通事件提交 [torch_npu/csrc/core/npu/NPUEvent.cpp:217](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/NPUEvent.cpp#L217) | 普通事件首次记录时在生产流设备上创建 ACL 句柄；复用时核对记录流的设备。把句柄、生产流和 flags 交给 `LaunchRecordEventTask`。 |
| ② 等待 | 等待 [torch_npu/csrc/core/npu/NPUEvent.cpp:226](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/NPUEvent.cpp#L226)；普通事件提交 [torch_npu/csrc/core/npu/NPUEvent.cpp:307](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/NPUEvent.cpp#L307) | 已创建的普通事件把同一句柄、消费流和 flags 交给 `LaunchWaitEventTask`。新建但从未创建句柄的普通事件走空操作。逐流队列模式下，先保证记录任务已经出队，再提交等待。 |
| ③ 提交 | 提交入口 [torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp:241](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp#L241)、[torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp:295](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp#L295)；直发 ACL [torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp:232](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp#L232)、[torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp:286](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/core/npu/interface/AsyncTaskQueueInterface.cpp#L286) | 直发分支调用 ACL；启用任务队列且流允许排队时，分别提交 `RECORD_EVENT` 和 `WAIT_EVENT`。 |
| ④ 出队 | 出队处理函数映射 [torch_npu/csrc/framework/OpParamMaker.cpp:814](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/framework/OpParamMaker.cpp#L814)、[torch_npu/csrc/framework/OpParamMaker.cpp:815](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/framework/OpParamMaker.cpp#L815) | 取出事件参数，在各自任务的流上执行下列两次不同的 ACL 调用。 |

两个调用在不同函数内：`RecordEventFunc` 中的 [torch_npu/csrc/framework/OpParamMaker.cpp:631](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/framework/OpParamMaker.cpp#L631)；`WaitEventFunc` 中的 [torch_npu/csrc/framework/OpParamMaker.cpp:650](../../../../../AI_LOOP/data/source_code/torch_npu/torch_npu/csrc/framework/OpParamMaker.cpp#L650)。

```cpp
// 生产流：事件记录点排在 y = x + 3 后面。
aclrtRecordEvent(cur_paras->event, stream);
// 消费流：等待同一事件，随后排入的 z = y * 2 才能读取 y。
aclrtStreamWaitEvent(stream, cur_paras->event);
```

## 用这个案例定位改动

- `torch_npu.npu.Stream` 可用，但同样用法从 `torch.cuda.Stream` 进入失败：先查第 2 步的补丁表、导出名和实例类型。
- 两个公开入口都可用，但在另一条流的上下文中会等错：按第 3、4 步核对两个 `self`、事件身份，以及显式流是否传到了绑定层。
- 绑定收到的流和事件正确，但只在启用任务队列时出错：对照第 5 步中入队类型、出队的流和事件句柄。核对的是消费流上后续计算得到的值；在建立依赖之前做全设备同步，会掩盖这类错误。
