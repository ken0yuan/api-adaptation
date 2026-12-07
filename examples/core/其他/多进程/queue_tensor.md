# 多进程：SimpleQueue 如何把一个 NPU 张量交给另一个进程

## 用户调用

父进程发送非连续视图，子进程在收到的视图上原地加 10。父进程检查子进程写入是否只影响视图覆盖的位置。`put()` 选择 reducer 并编码参数，`get()` 用这些参数在接收端还原视图。

```python
import torch
import torch.multiprocessing as mp
import torch_npu


def consume(rank, queue):
    torch.npu.set_device(0)
    view = queue.get()
    assert view.device == torch.device("npu:0")
    assert view.stride() == (2,) and view.storage_offset() == 1
    view.add_(10)
    torch.npu.synchronize()
    del view


if __name__ == "__main__":
    torch.npu.set_device(0)
    base = torch.arange(8, dtype=torch.float32, device="npu:0")
    view = base[1::2]
    queue = mp.get_context("spawn").SimpleQueue()
    queue.put(view)
    mp.spawn(consume, args=(queue,), nprocs=1)
    expected = torch.arange(base.numel(), dtype=base.dtype, device=base.device)
    expected[1::2].add_(10)
    torch.testing.assert_close(base, expected)
    queue.close()
    del view, base
    torch.npu.ipc_collect()
```

路径相对 .2.2 的 torch_npu 仓库根目录。torch_npu 提交为 `2244079c5cba`。下文用省略注释分开同一文件中不相邻的原文。

## 1. 导入 torch_npu 触发补丁管理器

`torch_npu/__init__.py`（第 47、55、64 行）

```python
def _initialize():
# …
    _apply_all_patches()
# …
_initialize()
```

模块末尾调用 _initialize()，它调用 _apply_all_patches()。队列创建之前，注册工作就已启动。

## 2. 补丁管理器执行已登记的 API 回调

`torch_npu/_init/patches/patch_manager.py`（第 210–214、155、158–159 行）

```python
def _apply_all_patches():
    PatchManager._register_builtin_patches()

    for group in PatchManager._resolve_patch_order():
        PatchManager.apply_registered_patches(group)
# …
        patches = cls._patch_groups.get(group, [])
# …
        for patch in patches[start:]:
            patch()
```

apply_registered_patches(group) 取出该组回调并逐一调用 patch()。下一段的装饰器将 apply_torch_api_patches 加入 api 组。

## 3. API 回调先安装 storage 方法，再包装 reducer

`torch_npu/_init/patches/api_patches.py`（第 4–6、15、21 行）

```python
@PatchManager.register_patch("api")
def apply_torch_api_patches():
    from torch_npu.multiprocessing.reductions import _add_reductions_methods
# …
    _add_storage_methods()
# …
    _add_reductions_methods()
```

_add_storage_methods() 把共享和重建方法装到 TypedStorage 与 UntypedStorage。随后 _add_reductions_methods() 替换序列化入口，这个顺序保证 reducer 调用 storage 方法时绑定已就绪。

## 4. 包装原函数，再让 PyTorch 重新注册 Tensor 的 reducer

`torch_npu/multiprocessing/reductions.py`（第 177–183 行）

```python
    _reduce_tensor = _npu_reduce_tensor(torch.multiprocessing.reductions.reduce_tensor)
    torch.multiprocessing.reductions.reduce_tensor = _reduce_tensor

    _reduce_storage = _npu_reduce_storage(torch.multiprocessing.reductions.reduce_storage)
    torch.multiprocessing.reductions.reduce_storage = _reduce_storage

    torch.multiprocessing.reductions.init_reductions()
```

包装器持有上游原函数，同时替换模块属性。最后调用 PyTorch 的 init_reductions()；只替换 Python 属性会让已经登记的 pickler 继续使用旧函数。

## 5. torch.Tensor 对应哪一个函数

`../pytorch/torch/multiprocessing/reductions.py`（第 5、625、642 行）

```python
from multiprocessing import reduction
# …
def init_reductions():
# …
    reduction.register(torch.Tensor, reduce_tensor)
```

reduction 是标准库 multiprocessing.reduction。这里读到的是上一步替换后的 reduce_tensor。它作为 torch.Tensor 对应的回调交给 ForkingPickler.register。

## 6. 用户调用 queue.put(view)，队列开始序列化

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/queues.py`（第 369–371、375–377 行）

```python
    def put(self, obj):
        # serialize the data before acquiring the lock
        obj = _ForkingPickler.dumps(obj)
# …
        else:
            with self._wlock:
                self._writer.send_bytes(obj)
```

SimpleQueue 在调用 put 的进程和线程内执行 dumps。只有序列化完成才发送字节，因此在这里可以直接看到发送端 reducer 的报错。普通 Queue 的序列化发生在后台 feeder 线程。

## 7. pickler 用注册表把这个 view 交给 NPU 包装器

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/reduction.py`（第 44–46、56、38–41、48–52 行）

```python
    def register(cls, type, reduce):
        '''Register a reduce function for a type.'''
        cls._extra_reducers[type] = reduce
# …
register = ForkingPickler.register
# …
    def __init__(self, *args):
        super().__init__(*args)
        self.dispatch_table = self._copyreg_dispatch_table.copy()
        self.dispatch_table.update(self._extra_reducers)
# …
    @classmethod
    def dumps(cls, obj, protocol=None):
        buf = io.BytesIO()
        cls(buf, protocol).dump(obj)
        return buf.getbuffer()
```

register 保存 type → reduce 的映射。dumps 新建 pickler，构造时复制该表，再调用 dump(obj)。处理普通 torch.Tensor 时，pickle 从表中取得对应函数，以 view 为参数。

## 8. 包装器先取上游元数据，仅对普通 NPU Tensor 导出句柄

`torch_npu/multiprocessing/reductions.py`（第 99–105、108–114、116–132 行）

```python
def _npu_reduce_tensor(func):
    @wraps(func)
    def wrapper(tensor):

        reduction = func(tensor)

        rebuild_func, rebuild_args = reduction
# …
        if rebuild_func is not rebuild_tensor:
            return reduction

        tensor_cls, storage, metadata = rebuild_args

        if storage._untyped_storage.device.type != "npu":
            return reduction
# …
        (
            tensor_offset,
            tensor_size,
            tensor_stride,
            requires_grad,
        ) = metadata

        (
            device,
            handle,
            storage_size_bytes,
            storage_offset_bytes,
            ref_counter_handle,
            ref_counter_offset,
            event_handle,
            event_sync_required,
        ) = storage._share_npu_()
```

func(tensor) 对本例返回 (rebuild_tensor, (type, storage, metadata))。这里保留张量的元素偏移、size、stride、requires_grad，再向该 typed storage 索取 8 个 IPC 字段。CPU 张量和使用其他重建函数的类型继续返回上游结果。

## 9. TypedStorage 转到 UntypedStorage，再进入原生扩展

`torch_npu/utils/storage.py`（第 126–131、85–86、81–82 行）

```python
    torch.UntypedStorage._share_npu_ = _share_npu_
    torch.UntypedStorage._new_shared_npu = _new_shared_npu
    torch.UntypedStorage._release_ipc_counter_npu = _release_ipc_counter_npu
    torch.TypedStorage._share_npu_ = _typed_storage_share_npu_
    torch.TypedStorage._new_shared_npu = _typed_storage_new_shared_npu
    torch.TypedStorage._release_ipc_counter_npu = _typed_storage_release_ipc_counter_npu
# …
def _typed_storage_share_npu_(self, *args, **kwargs):
    return self._untyped_storage._share_npu_(*args, **kwargs)
# …
def _share_npu_(self, *args, **kwargs):
    return torch_npu._C._share_npu_(self, *args, **kwargs)
```

前面安装的 TypedStorage._share_npu_ 指向 _typed_storage_share_npu_，它转给真正持有设备内存的 untyped storage。后者调用扩展的 _C._share_npu_。同表还装了对应的接收端入口。

## 10. 原生扩展怎样取得 IPC 方法表

`torch_npu/csrc/InitNpuBindings.cpp`（第 248 行）

```cpp
  AddPyMethodDefs(methods, torch_npu::reductions::reductions_functions());
```

扩展加载时将 reductions_functions() 返回的方法表并入模块。下一段表中的 _share_npu_ 和 _new_shared_npu 分别是发送、接收方向的实际绑定。

## 11. 扩展方法表选择导出函数，分配器交出句柄和偏移

`torch_npu/csrc/ipc/StorageSharing.cpp`（第 272–275、67–70、72–77 行）

```cpp
static struct PyMethodDef TorchReductionsMethods[] = {
    {"_share_npu_", THNPStorage_shareNpu, METH_O, nullptr},
    {"_release_ipc_counter_npu", THNPStorage_releaseIPCCounter, METH_VARARGS, nullptr},
    {"_new_shared_npu", THNPStorage_newSharedNpu, METH_VARARGS, nullptr},
// …
  if (storage.data()) {
    auto shandle = c10_npu::NPUCachingAllocator::shareIpcHandle(storage.mutable_data());
    _handle = PyBytes_FromStringAndSize(shandle.handle.c_str(), (Py_ssize_t)shandle.handle.size());
    _offset_bytes = PyLong_FromSsize_t((Py_ssize_t)shandle.offset);
// …
    at::DataPtr sent_data_ptr = torch_npu::ipc::GetNewRefCountedSentData(storage.mutable_data(), storage.device());
    auto old_data_ptr = storage.set_data_ptr(std::move(sent_data_ptr));
    auto sent_data = static_cast<torch_npu::ipc::NpuIPCSentData*>(storage.data_ptr().get_context());
    sent_data->set_original_ptr(std::move(old_data_ptr));
    _ref_counter = PyBytes_FromString((sent_data->handle()).c_str());
    _ref_counter_offset = THPUtils_packUInt64(sent_data->offset());
```

扩展初始化时 InitNpuBindings.cpp 的 AddPyMethodDefs(methods, reductions_functions()) 装载此表。发送端命中 THNPStorage_shareNpu，调用 shareIpcHandle，取得分配句柄及 storage 的字节偏移；GetNewRefCountedSentData 保留原设备指针并分配跨进程引用计数。StorageSharing.cpp 第 79–108 行把事件句柄、是否等待等也装入返回的 8 元组。

## 12. 按 storage 指针找到拥有它的设备分配器

`torch_npu/csrc/core/npu/NPUCachingAllocator.h`（第 564–566 行）

```cpp
inline ShareableHandle shareIpcHandle(void* ptr) {
  return get()->shareIpcHandle(ptr);
}
```

上一步 THNPStorage_shareNpu 把 storage.mutable_data() 传给这个入口。get() 取当前分配器，通过虚接口选择具体实现。

## 13. 从已分配的 Block 找到导出的内存范围

`torch_npu/csrc/core/npu/NPUCachingAllocator.cpp`（第 3976–3982、124–125、1718–1728 行）

```cpp
  ShareableHandle shareIpcHandle(void* ptr) override {
    Block* block = get_allocated_block(ptr);
    if (!block) {
      AT_ERROR("invalid device pointer: ", ptr);
    }
    return device_allocator[block->device]->shareIpcHandle(block);
  }
// …
static char SHAREABLE_HANDLE_VERSION = 1;
enum ShareableHandleType : char { SHAREABLE_NPU_MALLOC = 'c', SHAREABLE_NPU_EXPANDABLE_SEGMENT = 'e' };
// …
  ShareableHandle shareIpcHandle(Block* block) {
    std::lock_guard<std::recursive_mutex> lock(mutex);
    std::ostringstream ss;
    ss.put(SHAREABLE_HANDLE_VERSION);
    ptrdiff_t offset = 0;
    if (!block->expandable_segment_) {
      ss.put(SHAREABLE_NPU_MALLOC);
      size_t base_size;
      void* base_ptr = getBaseAllocation(block, &base_size);
      offset = (char*)block->ptr - (char*)base_ptr;

```

缓存分配器按指针定位 Block，再按 block 的 device 转给设备分配器。它先写一个版本字节 0x01，再按 block->expandable_segment_ 选择普通分配或可扩展段。这里的 offset 以字节计。

## 14. 普通块写入整个底层分配的 65 字节 key

`torch_npu/csrc/core/npu/NPUCachingAllocator.cpp`（第 974–976、1725–1739 行）

```cpp
struct handle_str {
  char data[kAclIpcHandleSize];
};
// …
      size_t base_size;
      void* base_ptr = getBaseAllocation(block, &base_size);
      offset = (char*)block->ptr - (char*)base_ptr;

      handle_str handle;
      auto it = ipc_handle_map.find(base_ptr);
      if (it == ipc_handle_map.end()) {
        NPU_CHECK_ERROR(c10_npu::acl::AclrtIpcMemGetExportKey(
            base_ptr, base_size, handle.data, kAclIpcHandleSize, ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION));
        ipc_handle_map[base_ptr] = handle;
      } else {
        handle = it->second;
      }
      ss.write((char*)&handle, kAclIpcHandleSize);
    } else {
```

getBaseAllocation 给出底层分配的起点与大小。导出 ACL key 时使用这块完整分配，发送 storage 的起点与它的距离另放在元组中。字节串依次是 01、63（字符 c）、65 字节原样 key，合计 67 字节。base_size 是 ACL 调用参数，接收端不会从字节串中读这个数。相同基址复用已导出的 key。

## 15. 可扩展段从覆盖的第一页起写入页大小、页数和每页的 token

`torch_npu/csrc/core/npu/NPUCachingAllocator.cpp`（第 1739–1746、662–665、501–519 行）

```cpp
    } else {
      ss.put(SHAREABLE_NPU_EXPANDABLE_SEGMENT);
      auto full_range = block->expandable_segment_->share(SegmentRange(block->ptr, block->size), ss);
      offset = (char*)block->ptr - (char*)full_range.ptr;
    }
    return ShareableHandle{offset, ss.str()};
  }

// …
  struct ShareHeader {
    size_t segment_size;
    size_t num_handles;
  };
// …
  SegmentRange share(SegmentRange range, std::ostream& buf) {
    auto begin = segmentLeft(range.ptr);
    auto end = segmentRight(range.ptr + range.size);
    ShareHeader header{segment_size_, end - begin};
    buf.write((const char*)&header, sizeof(ShareHeader));
    for (auto i : c10::irange(begin, end)) {
      // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
      auto& handle = handles_.at(i).value();
      if (!handle.shareableHandle) {
        uint64_t shareableHandle = 0;
        NPU_CHECK_ERROR(c10_npu::acl::AclrtMemExportToShareableHandle(
            handle.handle, ACL_MEM_HANDLE_TYPE_NONE, ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION, &shareableHandle));
        handle.shareableHandle = shareableHandle;
      }
      uint64_t shandle = *handle.shareableHandle;
      buf.write((const char*)&shandle, sizeof(uint64_t));
    }
    return rangeFromHandles(begin, end);
  }
```

字符 e 的值是 0x65。share 将 Block 范围向两端按物理页取整，end 为开区间，依次写 ShareHeader 和每个物理页的 uint64_t 共享 token。2.16 在 .2.2 的 aarch64 小端 ABI 上，将两个 8 字节 size_t 按声明顺序原样写出。页数 N 的句柄长度为 18 + 8N，单页为 26 字节。storage 字节偏移从返回的 full_range.ptr 起算。ss.str() 连同长度送回 Python，二进制中的零字节也参与传输。

## 16. 为当前发送分配可跨版本读取的引用计数槽

`torch_npu/csrc/ipc/NPUIPCTypes.cpp`（第 183–209 行）

```cpp
at::DataPtr GetNewRefCountedSentData(void* data, at::Device device) {
  {
    std::lock_guard<std::mutex> lock(npu_ipc_global_entities.ref_counters_mutex_);
    if (!npu_ipc_global_entities.next_available_ref_counters_file_) {
      std::string ref_counter_handle = at::NewProcessWideShmHandle();

      int flags = at::ALLOCATOR_MAPPED_SHAREDMEM | at::ALLOCATOR_MAPPED_EXCLUSIVE;
      at::DataPtr sptr = at::RefcountedMapAllocator::makeDataPtr(
          ref_counter_handle.c_str(), flags, sizeof(int64_t) * NPU_IPC_REF_COUNTER_FILE_SIZE, nullptr);
      auto rc =
          std::make_shared<NpuIPCRefCountersFile>(ref_counter_handle, NPU_IPC_REF_COUNTER_FILE_SIZE, std::move(sptr));
      npu_ipc_global_entities.ref_counters_files_[ref_counter_handle] = rc;
      npu_ipc_global_entities.next_available_ref_counters_file_ = rc;
    }
  }
  npu_ipc_global_entities.next_available_ref_counters_file_->set_counter(1);
  auto sent_data = new NpuIPCSentData(
      npu_ipc_global_entities.next_available_ref_counters_file_->handle(),
      npu_ipc_global_entities.next_available_ref_counters_file_->get_offset(),
      npu_ipc_global_entities.next_available_ref_counters_file_->counter_ptr(),
      device);

  npu_ipc_global_entities.next_available_ref_counters_file_->rotate_offset();
  if (!npu_ipc_global_entities.next_available_ref_counters_file_->have_offsets()) {
    npu_ipc_global_entities.next_available_ref_counters_file_.reset();
  }
  return at::DataPtr(data, sent_data, NpuIPCSentDataDelete, device);
```

回到 THNPStorage_shareNpu。GetNewRefCountedSentData 用 at::NewProcessWideShmHandle 命名，用 at::RefcountedMapAllocator 创建可跨进程打开的计数文件。有效载荷为 10,000 个 int64_t。消费端取得同一分配器返回的数据地址后，以槽号作 int64_t 数组下标。直接用 shm_open 后把文件首字节当计数，会把分配器自己的文件头当成槽。每次发送将当前槽置 1，随后换到下一槽；耗尽后换文件。StorageSharing 保存原 DataPtr，让消费者仍持有引用时显存保持有效。

## 17. 在生产流上记录可共享事件，或先同步生产流

`torch_npu/csrc/ipc/NPUIPCTypes.cpp`（第 158–159、164–172 行）

```cpp
  if (c10_npu::acl::IsSupportIpcEvent() &&
      npu_ipc_global_entities.sync_events_used_.load() < NPU_IPC_MAXIMUM_EVENTS_TO_USE) {
// …
    npu_ipc_global_entities.sync_events_used_++;
    event_ = c10_npu::NPUEvent(ACL_EVENT_IPC);
    event_.record(c10_npu::getCurrentNPUStream(device.index()));
    event_sync_required_ = true;
  } else {
    auto stream = c10_npu::getCurrentNPUStream(device.index());
    c10_npu::stream_synchronize(stream);
    event_sync_required_ = false;
  }
```

构造 NpuIPCSentData 时检查设备能力及进程内事件计数，上限常量 NPU_IPC_MAXIMUM_EVENTS_TO_USE 为 1000。记录事件时把等待标志置真，回退时直接同步当前生产流并置假。

## 18. 把显存句柄、storage 偏移、计数槽和事件交回 reducer

`torch_npu/csrc/ipc/StorageSharing.cpp`（第 79–89、95–108 行）

```cpp
    aclrtIpcEventHandle ipc_event_handle{};

    if (sent_data->event_sync_required_) {
      sent_data->event_.ipc_handle(&ipc_event_handle);
    }

    _event_handle =
        PyBytes_FromStringAndSize(reinterpret_cast<const char*>(&ipc_event_handle), ACL_IPC_EVENT_HANDLE_SIZE);

    _event_sync_required = PyBool_FromLong(sent_data->event_sync_required_);
  }
// …
  PyTuple_SET_ITEM(tuple.get(), 1, _handle.release());
  // Size(in bytes) of the real storage, note this is not the size of basePtr
  // memory block.
  PyTuple_SET_ITEM(tuple.get(), 2, size_bytes.release());
  // Offset(in bytes) of the real storage in the basePtr memory block.
  // NB: this offset MUST be in bytes instead of numel, since we use
  // (storage_handle, offset)
  //     as key in shared_cache(multiprocessing/reduction.py).
  //     Offset in numel cannot uniquely represent a storage.
  PyTuple_SET_ITEM(tuple.get(), 3, _offset_bytes.release());
  PyTuple_SET_ITEM(tuple.get(), 4, _ref_counter.release());
  PyTuple_SET_ITEM(tuple.get(), 5, _ref_counter_offset.release());
  PyTuple_SET_ITEM(tuple.get(), 6, _event_handle.release());
  PyTuple_SET_ITEM(tuple.get(), 7, _event_sync_required.release());
```

事件按 ACL_IPC_EVENT_HANDLE_SIZE 打包，等待标志决定接收端是否导入。元组下标 1 是分配器字节串，2 是实际 storage 字节数，3 是相对基址的字节偏移，4、5 是计数文件名与槽号，6、7 是事件与标志。用户切片的元素偏移还要由 Tensor reducer 单独保存。

## 19. 把消费者要执行的函数及全部实参写入消息

`torch_npu/multiprocessing/reductions.py`（第 134–155 行）

```python
        shared_cache[handle] = StorageWeakRef(storage)

        return (
            rebuild_npu_tensor,
            (
                tensor_cls,
                tensor_size,
                tensor_stride,
                tensor_offset,
                type(storage),
                tensor.dtype,
                device,
                handle,
                storage_size_bytes,
                storage_offset_bytes,
                requires_grad,
                ref_counter_handle,
                ref_counter_offset,
                event_handle,
                event_sync_required,
            ),
        )
```

pickle 按这个返回值编码重建函数及参数。tensor_offset 和 stride 按元素计；storage_offset_bytes 按字节计。这两种偏移在队列两端都必须保留。

## 20. queue.get() 解码并调用消息指定的重建函数

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/queues.py`（第 363–367 行）

```python
    def get(self):
        with self._rlock:
            res = self._reader.recv_bytes()
        # unserialize the data after having released the lock
        return _ForkingPickler.loads(res)
```

子进程读取同一管道。_ForkingPickler.loads 是 pickle.loads，遇到 reducer 所编码的重建操作就调用 rebuild_npu_tensor(*args)。用户的 queue.get() 返回前，这个重建必须完成。

## 21. 消费者以句柄和字节偏移查缓存，首次接收时导入 storage

`torch_npu/multiprocessing/reductions.py`（第 48–74 行）

```python
    # If storage_handle is None, storage points to nullptr.
    if storage_handle is None or storage_size_bytes == 0:
        storage = storage_cls(0, dtype=dtype, device=storage_device, _internal=True)
    else:
        storage = storage_from_cache(
            storage_cls, (storage_handle, storage_offset_bytes)
        )
        if storage is None:
            torch_npu.npu._lazy_init()
            storage = storage_cls._new_shared_npu(
                storage_device,
                storage_handle,
                storage_size_bytes,
                storage_offset_bytes,
                ref_counter_handle,
                ref_counter_offset,
                event_handle,
                event_sync_required,
            )
            shared_cache[(storage_handle, storage_offset_bytes)] = StorageWeakRef(
                storage
            )
        else:
            # We already ref counting this Storage, but producer needs new ref-counters to be released.
            storage_cls._release_ipc_counter_npu(
                ref_counter_handle, ref_counter_offset, device=storage_device
            )
```

本例为非空张量，且消费者第一次见到该句柄，因此触发 _new_shared_npu。重复接收且缓存仍有效时，复用原 storage，并释放新消息多给的引用计数；空 storage 则走首个分支。

## 22. 接收端 storage 包装把同一组参数传给 C++

`torch_npu/utils/storage.py`（第 93–94、89–90 行）

```python
def _typed_storage_new_shared_npu(*args, **kwargs):
    return torch.UntypedStorage._new_shared_npu(*args, **kwargs)
# …
def _new_shared_npu(*args, **kwargs):
    return torch_npu._C._new_shared_npu(*args, **kwargs)
```

storage_cls 在本例为 TypedStorage，先转给 torch.UntypedStorage._new_shared_npu，再调用 torch_npu._C._new_shared_npu。导出函数所在的同一张方法表将其绑定到 THNPStorage_newSharedNpu。

## 23. 接收函数取出完整字节串，带着设备和生产流依赖进入分配器

`torch_npu/csrc/ipc/StorageSharing.cpp`（第 144–155、178–182、189–198 行）

```cpp
  Py_ssize_t handle_size = 0;
  if (PyBytes_AsStringAndSize(handle, &buffer, &handle_size) == -1) {
    TORCH_CHECK(handle_size == expected_size, "incorrect handle", PTA_ERROR(ErrCode::PARAM));
  }
  return std::string(buffer, handle_size);
  END_HANDLE_TH_ERRORS_RET("")
}

static PyObject* THNPStorage_newSharedNpu(PyObject* _unused, PyObject* args) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(PyTuple_GET_SIZE(args) == 8, "tuple of 8 items expected", PTA_ERROR(ErrCode::PARAM));
  PyObject* _device = PyTuple_GET_ITEM(args, 0);
// …
  const auto device = c10::checked_convert<c10::DeviceIndex>(THPUtils_unpackLong(_device), "c10::DeviceIndex");
  c10_npu::NPUGuard device_guard(device);
  c10_npu::LazySetDevice(device);

  if (PyObject_IsTrue(_event_sync_required)) {
// …
    auto ipc_event_handle = reinterpret_cast<const aclrtIpcEventHandle*>(s_ipc_event_handle.c_str());
    c10_npu::NPUEvent npu_event(device, ipc_event_handle);
    npu_event.block(c10_npu::getCurrentNPUStream(device));
  }

  std::string s_handle = THNPStorage_bytesAsHandleString(_handle, c10_npu::kAclIpcHandleSize);
  if (s_handle.empty()) {
    return nullptr;
  }
  std::shared_ptr<void> basePtr = c10_npu::NPUCachingAllocator::getIpcDevPtr(s_handle);
```

Python 重建函数已选定设备。需要等待时，接收端先在自己的当前流上阻塞至生产事件完成，再将整个 s_handle 交给 getIpcDevPtr。传入的是含长度的 std::string，同一个入口接受历史 65 字节 key、普通块和多页可扩展段。

## 24. 当前缓存分配器在映射缓存未命中时才构造解码器

`torch_npu/csrc/core/npu/NPUCachingAllocator.h`（第 560–562 行）

```cpp
inline std::shared_ptr<void> getIpcDevPtr(std::string handle) {
  return get()->getIpcDevPtr(handle);
}
```

与发送端同理，get() 把导入交给当前 NPU 分配器。

## 25. 按句柄查现有映射，再用设备和同一字节串构造缓存项

`torch_npu/csrc/core/npu/NPUCachingAllocator.cpp`（第 4429–4444 行）

```cpp
  std::shared_ptr<void> getIpcDevPtr(std::string handle) override {
    std::lock_guard<std::mutex> lock(IpcMutex);

    auto iter = ipcMemHandle_to_devptr.find(handle);
    if (iter != ipcMemHandle_to_devptr.end()) {
      auto devptr = iter->second.wp_.lock();
      TORCH_INTERNAL_ASSERT(devptr, "entry in cache has missing shared_ptr");
      return devptr;
    }
    int curr_device = 0;
    NPU_CHECK_ERROR(c10_npu::GetDevice(&curr_device));
    auto inserted = ipcMemHandle_to_devptr.insert(
        iter,
        {handle,
         MemHandleCacheEntry(static_cast<c10::DeviceIndex>(curr_device), handle, *device_allocator[curr_device])});
    auto sp = std::shared_ptr<void>(inserted->second.ptr(), [handle, this](void* ptr) {
```

缓存命中取回现有共享指针。首次导入调用 MemHandleCacheEntry 构造函数；接下来两个分支都从这个构造函数开始。

## 26. 解码历史 raw key 与两个 2.16 类型标记

`torch_npu/csrc/core/npu/NPUCachingAllocator.cpp`（第 4365–4391 行）

```cpp
  struct MemHandleCacheEntry {
    MemHandleCacheEntry(c10::DeviceIndex device, std::string& handle, const DeviceCachingAllocator& allocator)
        : device_(device) {
      int type = SHAREABLE_NPU_MALLOC;
      std::istringstream ss(handle);
      if (handle.size() != kAclIpcHandleSize) {
        auto version = ss.get();
        TORCH_CHECK(
            version <= SHAREABLE_HANDLE_VERSION,
            "received sharable handle from a future version of torch that this version does not know how to handle",
            PTA_ERROR(ErrCode::NOT_SUPPORT));
        type = ss.get();
      }
      // otherwise this is coming from an old pytorch where it has to be a raw
      // SHAREABLE_NPU_MALLOC
      if (type == SHAREABLE_NPU_MALLOC) {
        handle_str handle_r;
        ss.read(handle_r.data, kAclIpcHandleSize);
        NPU_CHECK_ERROR(c10_npu::acl::AclrtIpcMemImportByKey(
            &npu_ipc_ptr_, handle_r.data, ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS));
        handle_s.assign(handle_r.data, kAclIpcHandleSize);
      } else if (type == SHAREABLE_NPU_EXPANDABLE_SEGMENT) {
        expandable_segment_ = ExpandableSegment::fromShared(device, ss).release();
      } else {
        TORCH_INTERNAL_ASSERT(false, "Unexpected or illformed shareable handle type");
      }
    }
```

先判断长度。65 字节表示历史普通块，流位置保持在第 0 字节；其他长度先读版本和类型，拒绝未来版本。普通块从当前位置精确读 65 字节，使用 ENABLE_PEER_ACCESS 导入 ACL key。类型 e 则把已经越过前两个字节的同一输入流传给 fromShared。

## 27. 按发送方记录的页数逐页导入，并映射到连续虚拟地址

`torch_npu/csrc/core/npu/NPUCachingAllocator.cpp`（第 521–537、570–576 行）

```cpp
  static std::unique_ptr<ExpandableSegment> fromShared(c10::DeviceIndex device, std::istream& buf) {
    ShareHeader header{};
    buf.read((char*)&header, sizeof(ShareHeader));
    auto segment = std::make_unique<ExpandableSegment>(device, std::nullopt, header.segment_size, header.num_handles);
    for (auto i : c10::irange(header.num_handles)) {
      (void)i;
      uint64_t shareableHandle = 0;
      buf.read((char*)&shareableHandle, sizeof(uint64_t));

      int32_t deviceId = static_cast<int32_t>(device);
      aclrtDrvMemHandle handle;
      NPU_CHECK_ERROR(c10_npu::acl::AclrtMemImportFromShareableHandle(shareableHandle, deviceId, &handle));
      segment->handles_.emplace_back(Handle{handle, shareableHandle});
    }
    segment->mapAndSetAccess(0, header.num_handles);
    return segment;
  }
// …
  void mapAndSetAccess(size_t begin, size_t end) {
    for (auto i : c10::irange(begin, end)) {
      NPU_CHECK_ERROR(c10_npu::acl::AclrtMapMem(
          (char*)ptr_ + i * segment_size_, segment_size_, 0, handles_.at(i).value().handle, 0, getHcclComm()));
    }
    TORCH_NPU_MEMORY_LOGD("NPUCachingAllocator mapAndSetAccess: segment_size=%zu", segment_size_);
  }
```

先读与发送端完全一致的 ShareHeader。按 header.segment_size 与 header.num_handles 建立当前设备上的段，接着每读一个 64 位 token 就导入一个物理页。mapAndSetAccess 把第 i 页映射到保留基址 + i × 页大小。普通块返回 ACL 提供的地址，可扩展段返回新段的虚拟基址。

## 28. 用 storage 字节偏移从映射基址恢复设备指针

`torch_npu/csrc/ipc/StorageSharing.cpp`（第 198–206、214–224、250–256 行）

```cpp
  std::shared_ptr<void> basePtr = c10_npu::NPUCachingAllocator::getIpcDevPtr(s_handle);

  // Offset the basePtr to reconstruct the real storage
  // devPtr = basePtr + storage_offset
  void* devPtr = basePtr.get();
  devPtr = (char*)devPtr + storage_offset_bytes;

  std::string ref_counter_handle = PyBytes_AS_STRING(_ref_counter);
  ptrdiff_t ref_counter_offset = (ptrdiff_t)THPUtils_unpackLong(_ref_counter_offset);
// …

  auto ctx = std::make_unique<IpcDeleterContext>();
  ctx->ref_counter_handle = std::move(ref_counter_handle);
  ctx->ref_counter_offset = ref_counter_offset;
  ctx->device = device;
  ctx->received_data.shared_ptr_ = std::move(basePtr);

  auto cur_device = c10_npu::current_device();
  c10::DataPtr data_ptr(
      devPtr,
      ctx.release(),
// …
  c10::intrusive_ptr<c10::StorageImpl> base = c10::make_intrusive<NPUStorageImpl>(
      c10::StorageImpl::use_byte_size_t(), storage_size, std::move(data_ptr), nullptr, false);

  base->set_resizable(false);
  base->set_received_cuda(true);

  return THPStorage_NewWithStorage(THPStorageClass, std::move(base));
```

消费者只在基址上加 storage_offset_bytes。NPUStorageImpl 的容量是消息中的实际 storage 字节数，收到的 storage 被标成不可扩容、不可直接跨进程再转发。DataPtr 的 context 保留映射与计数槽，随后 Python 才能在 storage 上按元素偏移还原视图。

## 29. 在导入的 storage 上恢复张量视图，交回 worker

`torch_npu/multiprocessing/reductions.py`（第 76–96 行）

```python
    _storage = (
        storage
        if isinstance(storage, torch.UntypedStorage)
        else storage._untyped_storage
    )

    t = torch._utils._rebuild_tensor(
        torch.storage.TypedStorage(wrap_storage=_storage, dtype=dtype, _internal=True),
        tensor_offset,
        tensor_size,
        tensor_stride,
    )

    if tensor_cls == torch.nn.parameter.Parameter:
        # It is crucial for integer tensors to receive
        # the requires_grad=False as an argument in the constructor
        t = torch.nn.parameter.Parameter(t, requires_grad=requires_grad)
    else:
        t.requires_grad = requires_grad

    return t
```

`torch._utils._rebuild_tensor` 根据 dtype、元素偏移、size 和 stride 还原视图。`queue.get()` 把它交给子进程，子进程写入并同步后父进程才能检查共享数据。重建必须保留偏移和步幅，使写入只作用于基张量中视图覆盖的位置。

## 30. 消费者最后释放 storage 时归还本条消息的槽

`torch_npu/csrc/ipc/StorageSharing.cpp`（第 225–246 行）

```cpp
      +[](void* ctx_) {
        std::unique_ptr<IpcDeleterContext> ctx(static_cast<IpcDeleterContext*>(ctx_));

        ctx->received_data.shared_ptr_.reset();

        try {
          c10_npu::stream_synchronize(c10_npu::getCurrentNPUStream(ctx->device));
        } catch (c10::Error& err) {
          // Already warned inside of producer process
        }

        int flags = at::ALLOCATOR_MAPPED_SHAREDMEM | at::ALLOCATOR_MAPPED_NOCREATE;
        try {
          auto sptr = at::RefcountedMapAllocator::makeDataPtr(
              ctx->ref_counter_handle.c_str(),
              flags,
              sizeof(int64_t) * torch_npu::ipc::NPU_IPC_REF_COUNTER_FILE_SIZE,
              nullptr);
          *(static_cast<int64_t*>(sptr.get()) + ctx->ref_counter_offset) -= 1;
        } catch (c10::Error& err) {
          // Already warned inside of producer process
        }
```

DataPtr 析构时取回 context，释放映射并处理消费流，再通过原计数文件名、NOCREATE 和同一有效载荷大小重新取得数据地址，按槽号递减。接收缓存命中时没有新 storage 析构，因此前面的 _release_ipc_counter_npu 必须立即执行同一减计数操作。生产者已退出时，原实现对打开文件失败采取尽力清理。

## 31. 生产者回收不再由消费者持有的分配

`torch_npu/csrc/ipc/NPUIPCTypes.cpp`（第 116–125、212–221、229 行）

```cpp
void NpuIPCSentDataDelete(void* ptr) {
  std::unique_ptr<NpuIPCSentData> sent_data(static_cast<NpuIPCSentData*>(ptr));
  if (!NpuIPCGlobalEntities::alive) {
    return;
  }
  if (sent_data->counter_value() > 0) {
    npu_ipc_global_entities.NpuIPCSentDataLimbo_.add(std::move(sent_data));
  }
  npu_ipc_global_entities.NpuIPCSentDataLimbo_.collect();
}
// …
bool NpuIPCCollect() {
  if (!NpuIPCGlobalEntities::alive) {
    return true;
  }
  bool freed_memory = npu_ipc_global_entities.NpuIPCSentDataLimbo_.collect();
  if (npu_ipc_global_entities.NpuIPCSentDataLimbo_.size() == 0) {
    npu_ipc_global_entities.safe_clean_current_file();
  }
  return freed_memory;
}
// …
REGISTER_FREE_MEMORY_CALLBACK("npu_ipc_collect", NpuIPCCollectCallback);
```

生产者的 DataPtr 析构时检查对应的计数，仍在使用的原分配进入等待列表。ipc_collect 和分配器的空闲内存回调重新扫描；计数清零后才析构保存的原指针。普通块释放时还要清发送侧基址到 key 的登记。

## 32. 在最后一份导入映射消失时关闭普通 key 或销毁可扩展段

`torch_npu/csrc/core/npu/NPUCachingAllocator.cpp`（第 3308–3313、4398–4411、4444–4458 行）

```cpp
    auto it = ipc_handle_map.find(block->ptr);
    if (it != ipc_handle_map.end()) {
      NPU_CHECK_ERROR(c10_npu::acl::AclrtIpcMemClose(it->second.data));
      ipc_handle_map.erase(it);
    }

// …
    void clear() {
      if (npu_ipc_ptr_) {
        {
          c10_npu::NPUGuard device_guard(device_);
          c10_npu::npuSynchronizeDevice(true);
        }
        NPU_CHECK_ERROR(c10_npu::acl::AclrtIpcMemClose(handle_s.c_str()));
        npu_ipc_ptr_ = nullptr;
      }
      if (expandable_segment_) {
        delete expandable_segment_;
        expandable_segment_ = nullptr;
      }
    }
// …
    auto sp = std::shared_ptr<void>(inserted->second.ptr(), [handle, this](void* ptr) {
      std::unique_lock<std::mutex> deleter_lock(IpcMutex);

      auto it = ipcMemHandle_to_devptr.find(handle);
      TORCH_INTERNAL_ASSERT(it != ipcMemHandle_to_devptr.end());
      auto entry = std::move(it->second);
      ipcMemHandle_to_devptr.erase(it);

      // ExpandableSegment synchronizes on destruction in unmapHandles, so
      // we need to release the lock first to minimize the performance hit.
      deleter_lock.unlock();
      entry.clear();
    });
    inserted->second.wp_ = sp;
    return sp;
```

发送端释放底层分配时关闭并清除基址缓存。接收端把映射的所有权交给共享指针；其 deleter 先移除缓存项、解锁，再清理设备资源。普通块走 ACL 关闭，可扩展段由析构函数释放映射与物理页。这与上一节计数归还分别处理两个进程各自拥有的资源。
