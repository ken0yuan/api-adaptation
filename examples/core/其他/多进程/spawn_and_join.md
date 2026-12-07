# 多进程：从 spawn 启动两个 worker，到父进程回收结果

## 用户调用

两个 worker 分别给 CPU 张量的两个位置写入 1 和 2。父进程选择共享策略、启动 worker，再等到所有写入完成。最后一段单独构造兼容类，验证它对一个尚未结束的进程如何返回。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu
import torch.multiprocessing as mp
from torch.multiprocessing.spawn import spawn


def increment(rank, values):
    values[rank] += rank + 1


def main():
    strategies = mp.get_all_sharing_strategies()
    original = mp.get_sharing_strategy()
    assert original in strategies
    try:
        for strategy in sorted(strategies):
            mp.set_sharing_strategy(strategy)
            assert mp.get_sharing_strategy() == strategy
            values = torch.zeros(2, dtype=torch.int64)
            group = spawn(increment, (values,), nprocs=2, join=False)
            while not group.join():
                pass
            assert values.tolist() == [1, 2]
    finally:
        mp.set_sharing_strategy(original)

    with TemporaryDirectory() as directory:
        ctx = mp.get_context("spawn")
        gate = ctx.Event()
        child = ctx.Process(target=gate.wait, args=(60,))
        child.start()
        legacy = mp.SpawnContext([child], [str(Path(directory) / "error")])
        try:
            assert legacy.join(timeout=0) is False
        finally:
            gate.set()
            child.join(60)
        assert legacy.join(timeout=5) is True and child.exitcode == 0


if __name__ == "__main__":
    main()
```

以下路径相对 torch_npu 仓库根目录。源码摘录对应 torch_npu `2244079c5cba`、PyTorch `f4de4e9` 和 CPython `3.11.17`。同一文件中不相邻的源码用省略注释分隔。

## 1. 两个查询读取当前进程的 CPU 共享策略

`../pytorch/torch/multiprocessing/__init__.py`（第 53–58、74–84 行）

```python
if sys.platform == "darwin" or sys.platform == "win32":
    _sharing_strategy = "file_system"
    _all_sharing_strategies = {"file_system"}
else:
    _sharing_strategy = "file_descriptor"
    _all_sharing_strategies = {"file_descriptor", "file_system"}
# …
    _sharing_strategy = new_strategy


def get_sharing_strategy():
    """Return the current strategy for sharing CPU tensors."""
    return _sharing_strategy


def get_all_sharing_strategies():
    """Return a set of sharing strategies supported on a current system."""
    return _all_sharing_strategies
```

get_all_sharing_strategies() 给出可选集合；get_sharing_strategy() 读取当前值。用户的 setter 更新同一个模块变量，下一次序列化 CPU storage 时会读取它。这里没有调用设备 API。

## 2. spawn 调用 start_processes，并为每个 rank 设置回调

`../pytorch/torch/multiprocessing/spawn.py`（第 309、349、261、278–285、287–291、300–302 行）

```python
def spawn(fn, args=(), nprocs=1, join=True, daemon=False, start_method="spawn"):
# …
    return start_processes(fn, args, nprocs, join, daemon, start_method="spawn")
# …
    mp = multiprocessing.get_context(start_method)
# …
        process = mp.Process(  # pyrefly: ignore  # missing-attribute
            target=_wrap,
            args=(fn, i, args, tf.name),
            daemon=daemon,
        )

        process.start()
        return i, process, tf.name
# …
    if not start_parallel:
        for i in range(nprocs):
            idx, process, tf_name = start_process(i)
            error_files[idx] = tf_name
            processes[idx] = process
# …
    context = ProcessContext(processes, error_files)
    if not join:
        return context
```

数据库正名 spawn.spawn 使用上面的模块函数，mp.spawn 是它的包级导出。i 依次为 0、1；新进程实际 target 是 _wrap，它的实参含用户函数、rank、共享张量所在的 args 和错误文件名。join=False 将 ProcessContext 返回给父进程。

## 3. Process.start() 如何选中 spawn 启动器

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/context.py`（第 306–308、283–288 行）

```python
    class SpawnContext(BaseContext):
        _name = 'spawn'
        Process = SpawnProcess
# …
    class SpawnProcess(process.BaseProcess):
        _start_method = 'spawn'
        @staticmethod
        def _Popen(process_obj):
            from .popen_spawn_posix import Popen
            return Popen(process_obj)
```

spawn 的 start_processes 使用 multiprocessing.get_context("spawn")。因此 process 是 SpawnProcess；BaseProcess.start() 中的 self._Popen(self) 经此处的 _Popen 构造 popen_spawn_posix.Popen。构造函数经父类调用 self._launch(process_obj)。

## 4. 启动器将 worker 实参交给 ForkingPickler

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/popen_spawn_posix.py`（第 42–47、55–59 行）

```python
        prep_data = spawn.get_preparation_data(process_obj._name)
        fp = io.BytesIO()
        set_spawning_popen(self)
        try:
            reduction.dump(prep_data, fp)
            reduction.dump(process_obj, fp)
# …
            cmd = spawn.get_command_line(tracker_fd=tracker_fd,
                                         pipe_handle=child_r)
            self._fds.extend([child_r, child_w])
            self.pid = util.spawnv_passfds(spawn.get_executable(),
                                           cmd, self._fds)
```

Process.start() 经 SpawnProcess._Popen 进入此 _launch。reduction.dump(process_obj, fp) 用 ForkingPickler 序列化包含 worker 和 args 的进程对象；spawnv_passfds 启动新解释器。Tensor 的设备类型决定后面的 reducer 分支。

## 5. 序列化进程对象时，按参数类型查找 reducer

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/reduction.py`（第 58–60、38–46 行）

```python
def dump(obj, file, protocol=None):
    '''Replacement for pickle.dump() using ForkingPickler.'''
    ForkingPickler(file, protocol).dump(obj)
# …
    def __init__(self, *args):
        super().__init__(*args)
        self.dispatch_table = self._copyreg_dispatch_table.copy()
        self.dispatch_table.update(self._extra_reducers)

    @classmethod
    def register(cls, type, reduce):
        '''Register a reduce function for a type.'''
        cls._extra_reducers[type] = reduce
```

上一段的 reduction.dump 把完整 Process 对象交给 ForkingPickler。pickler 将注册的 _extra_reducers 合入 dispatch_table，因此遇到进程参数中的 values 时会按 torch.Tensor 处理，继续处理返回的 storage。

## 6. CPU storage 的 reducer 读取刚选定的策略

`../pytorch/torch/multiprocessing/reductions.py`（第 393–399、579–580、630–636、641–642、603–606、614–619 行）

```python
    metadata = (
        tensor.storage_offset(),
        tensor.size(),
        tensor.stride(),
        tensor.requires_grad,
    )
    return (rebuild_tensor, (type(tensor), storage, metadata))
# …
def reduce_typed_storage(storage):
    return (rebuild_typed_storage, (storage._untyped_storage, storage.dtype))
# …
    for t in torch._storage_classes:
        if t.__name__ == "UntypedStorage":
            reduction.register(t, reduce_storage)
        else:
            reduction.register(t, reduce_typed_storage_child)

    reduction.register(torch.storage.TypedStorage, reduce_typed_storage)
# …
    # TODO: Maybe this should be in tensor_classes? :)
    reduction.register(torch.Tensor, reduce_tensor)
# …
    elif get_sharing_strategy() == "file_system":
        metadata = storage._share_filename_cpu_()
        cache_key = metadata[1]
        rebuild = rebuild_storage_filename
# …
    else:
        fd, size = storage._share_fd_cpu_()
        df = multiprocessing.reduction.DupFd(fd)
        cache_key = fd_id(fd)
        metadata = (df, size)
        rebuild = rebuild_storage_fd  # type: ignore[assignment]
```

Tensor、TypedStorage 和 UntypedStorage 的 reducer 各自注册。序列化器递归处理返回参数：普通 CPU Tensor 给出 typed storage，后者给出 untyped storage，最终 reduce_storage() 调用 get_sharing_strategy()。本例非空张量走文件名或文件描述符分支；接收侧据此映射同一份 CPU 数据。

## 7. 新解释器加载进程对象并运行用户函数

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/spawn.py`（第 122、129–135 行）

```python
    exitcode = _main(fd, parent_sentinel)
# …
        try:
            preparation_data = reduction.pickle.load(from_parent)
            prepare(preparation_data)
            self = reduction.pickle.load(from_parent)
        finally:
            del process.current_process()._inheriting
    return self._bootstrap(parent_sentinel)
```

子进程先 prepare，再反序列化进程对象，调用其 _bootstrap()。BaseProcess.run() 执行 self._target(*self._args, **self._kwargs)，这里 target 是 start_processes 保存的 _wrap。

## 8. run() 把保存的 target 和 args 代回真实调用

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/process.py`（第 290、307、314、107–108 行）

```python
    def _bootstrap(self, parent_sentinel=None):
# …
                self._after_fork()
# …
                self.run()
# …
        if self._target:
            self._target(*self._args, **self._kwargs)
```

上一段的 _bootstrap() 最后执行 self.run()。spawn 子进程的 _after_fork() 是空操作。run() 代入的 target 是 _wrap，实际调用相当于 _wrap(increment, rank, (values,), error_file)。

## 9. worker 入口把 rank 传给用户；join() 按 sentinel 回收

`../pytorch/torch/multiprocessing/spawn.py`（第 88–89、103–105、108–114、149–152、155–166、216–220 行）

```python
    try:
        fn(i, *args)
# …
        with open(error_file, "wb") as fh:
            pickle.dump(traceback.format_exc(), fh)
        sys.exit(1)
# …
class ProcessContext:
    def __init__(self, processes, error_files):
        self.error_files = error_files
        self.processes = processes
        self.sentinels = {
            process.sentinel: index for index, process in enumerate(processes)
        }
# …
        ready = multiprocessing.connection.wait(
            self.sentinels.keys(),
            timeout=timeout,
        )
# …
        for sentinel in ready:
            index = self.sentinels.pop(sentinel)
            process = self.processes[index]
            process.join()
            if process.exitcode != 0:
                error_index = index
                break

        # Return if there was no error.
        if error_index is None:
            # Return whether or not all processes have been joined.
            return len(self.sentinels) == 0
# …
        with open(self.error_files[error_index], "rb") as fh:
            original_trace = pickle.load(fh)
        msg = f"\n\n-- Process {error_index:d} terminated with the following error:\n"
        msg += original_trace
        raise ProcessRaisedException(msg, error_index, failed_process.pid)
```

fn(i, *args) 对应用户的 increment(rank, values)。正常返回后父进程的 join() 等就绪 sentinel，回收对应进程，全部成功才返回 True。若 worker 抛 Python 异常，_wrap 保存 traceback 并以非零码退出；join() 清理同组进程，再读取错误文件、抛 ProcessRaisedException。没有错误文件的非零退出走 ProcessExitedException。

## 10. 兼容类 SpawnContext 继承同一个 join()

`../pytorch/torch/multiprocessing/spawn.py`（第 223–228 行）

```python
class SpawnContext(ProcessContext):
    def __init__(self, processes, error_files):
        warnings.warn(
            "SpawnContext is renamed to ProcessContext since 1.4 release.", stacklevel=2
        )
        super().__init__(processes, error_files)
```

示例最后用真实子进程和错误文件路径显式构造这个兼容类。super().__init__ 建立相同的 sentinel 映射；legacy.join(timeout=0) 和前面 group.join() 进入同一份实现。公开 spawn(join=False) 自己构造的是 ProcessContext。
