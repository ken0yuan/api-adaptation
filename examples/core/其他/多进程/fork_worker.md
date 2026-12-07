# 多进程：从 Process.start() 追到 NPU 的 fork 保护

## 用户调用

Linux 父进程已经初始化 NPU。调用 `child.start()` 之后，子进程应在进入设备运行时之前拒绝再次初始化。worker 只捕获这项预期错误，父进程通过退出码确认。

```python
import torch
import torch_npu
import torch.multiprocessing as mp


def worker():
    try:
        torch.npu.init()
    except RuntimeError as exc:
        if "Cannot re-initialize NPU in forked subprocess" in str(exc):
            return
        raise
    raise AssertionError("fork 子进程意外完成了 NPU 初始化")


if __name__ == "__main__":
    torch.npu.init()
    child = mp.get_context("fork").Process(target=worker)
    child.start()
    child.join()
    assert child.exitcode == 0
```

路径相对 .2.2 的 torch_npu 仓库根目录。torch_npu 提交为 `2244079c5cba`。下文用省略注释分开同一文件中不相邻的原文。

## 1. 导入 NPU 模块，把子进程回调交给标准库

`torch_npu/npu/__init__.py`（第 151、222–223、227、346 行）

```python
from multiprocessing.util import register_after_fork as _register_after_fork
# …
_is_internal_in_bad_fork = False
_initialized = False
# …
_original_pid = False
# …
_register_after_fork(_after_fork, _after_fork)
```

导入时创建三项进程状态，最后一行把同一个模块级函数作为对象和回调传给标准库。先看这次注册写到哪里，才能找到之后究竟是谁调用了它。

## 2. 标准库保存稍后要调用的 func 和 obj

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/util.py`（第 174–175 行）

```python
def register_after_fork(obj, func):
    _afterfork_registry[(next(_afterfork_counter), id(obj), func)] = obj
```

这里的 `func`、`obj` 都是 torch_npu 的 `_after_fork`。父进程此刻只登记函数；fork 出来的子进程会继承这张表。

## 3. 父进程的 init() 进入 _lazy_init()，写入 PID

`torch_npu/npu/__init__.py`（第 251、261、295、305–307、324–326、335 行）

```python
def init():
# …
    torch_npu.npu._lazy_init()
# …
def _lazy_init():
# …
    global _initialized, _original_pid, _queued_calls
    if _initialized or hasattr(_tls, 'is_initializing'):
        return
# …
        torch_npu._C._npu_init()

        _original_pid = os.getpid()
# …
        _initialized = True
```

函数体中的 `torch_npu.npu._lazy_init()` 是用户入口与保护逻辑之间的直接调用。首次初始化会调用原生绑定，成功后保存当前 PID，处理完延迟调用再置 `_initialized=True`。这正是子进程随后要辨认的两项状态。

## 4. 父进程的原生初始化具体调用谁

`torch_npu/csrc/npu/Module.cpp`（第 2434、682–688 行）

```cpp
    {"_npu_init", (PyCFunction)THNPModule_initExtension, METH_NOARGS, nullptr},
// …
static PyObject* THNPModule_initExtension(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    c10_npu::NpuSysCtrl::SysStatus status = c10_npu::NpuSysCtrl::GetInstance().Initialize();
    if (status != c10_npu::NpuSysCtrl::SysStatus::INIT_SUCC) {
      throw python_error();
    }
```

上一步的 _C._npu_init() 从方法表进入 THNPModule_initExtension，由它调用 NpuSysCtrl::GetInstance().Initialize()。该函数完成并返回 Python 后，_lazy_init() 才保存父 PID。父进程随后调用 child.start()。

## 5. Process.start() 把当前进程对象交给启动器

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/process.py`（第 110、121–122 行）

```python
    def start(self):
# …
        self._popen = self._Popen(self)
        self._sentinel = self._popen.sentinel
```

用户从 fork 上下文取得的 child 是 ForkProcess 实例。继承来的 start() 把 self 交给该类型的 _Popen；返回给父进程的对象持有等待退出所需的 sentinel。

## 6. fork 上下文选择 popen_fork.Popen

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/context.py`（第 302–304、276–281 行）

```python
    class ForkContext(BaseContext):
        _name = 'fork'
        Process = ForkProcess
# …
    class ForkProcess(process.BaseProcess):
        _start_method = 'fork'
        @staticmethod
        def _Popen(process_obj):
            from .popen_fork import Popen
            return Popen(process_obj)
```

这里是动态方法查找的接点。ForkContext.Process 明确指向 ForkProcess，它的 _Popen 导入并构造下一段的 Popen。

## 7. 执行 os.fork()；子进程进入 _bootstrap()

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/popen_fork.py`（第 12–19、62、65–71 行）

```python
class Popen(object):
    method = 'fork'

    def __init__(self, process_obj):
        util._flush_std_streams()
        self.returncode = None
        self.finalizer = None
        self._launch(process_obj)
# …
    def _launch(self, process_obj):
# …
        child_r, parent_w = os.pipe()
        self.pid = os.fork()
        if self.pid == 0:
            try:
                os.close(parent_r)
                os.close(parent_w)
                code = process_obj._bootstrap(parent_sentinel=child_r)
```

Popen 构造函数调用 _launch。在子进程中 fork 的返回值为 0，process_obj 就是前面传入的 child。子进程从 _bootstrap 继续执行。

## 8. 在调用用户 worker 之前运行已登记的回调

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/process.py`（第 290、307、314、338–342 行）

```python
    def _bootstrap(self, parent_sentinel=None):
# …
                self._after_fork()
# …
                self.run()
# …
    @staticmethod
    def _after_fork():
        from . import util
        util._finalizer_registry.clear()
        util._run_after_forkers()
```

同一个 _bootstrap 先调用 self._after_fork()，后调用 self.run()。ForkProcess 继承这里的标准库 _after_fork；它调用 util._run_after_forkers()。这个同名标准库方法负责遍历回调，并非 torch_npu 的回调本身。

## 9. 注册表中的 func(obj) 真正调用 torch_npu

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/util.py`（第 165–172 行）

```python
def _run_after_forkers():
    items = list(_afterfork_registry.items())
    items.sort()
    for (index, ident, func), obj in items:
        try:
            func(obj)
        except Exception as e:
            info('after forker raised exception %s', e)
```

第 2 步登记的条目被取出。代入实参，这一行执行的是 torch_npu.npu._after_fork(torch_npu.npu._after_fork)。至此从 child.start() 到 NPU 回调的间接调用闭合。

## 10. 回调核对父 PID，清除继承状态并调用原生重置接口

`torch_npu/npu/__init__.py`（第 338–343 行）

```python
def _after_fork(arg):
    global _initialized, _is_internal_in_bad_fork
    if _initialized and _original_pid != os.getpid():
        _initialized = False
        _is_internal_in_bad_fork = True
        torch_npu._C._npu_set_run_yet_variable_to_false()
```

父进程已初始化，而当前 PID 已变，因此条件成立。清 _initialized 让 Python 初始化入口下次继续检查；置 bad-fork 标志告诉它应拒绝初始化。最后一行进入扩展绑定。

## 11. 扩展将 Python 方法名绑定到 C++ 函数

`torch_npu/csrc/npu/Module.cpp`（第 2435–2438、1826–1831 行）

```cpp
    {"_npu_set_run_yet_variable_to_false",
     (PyCFunction)THNPModule_set_run_yet_variable_to_false_wrap,
     METH_NOARGS,
     nullptr},
// …
PyObject* THNPModule_set_run_yet_variable_to_false_wrap(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  torch_npu::utils::npu_set_run_yet_variable_to_false();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
```

方法表给出真实函数指针。绑定函数直接调用下一段的 utils::npu_set_run_yet_variable_to_false()。

## 12. 重置 C++ 首次访问设备的判断

`torch_npu/csrc/utils/LazyInit.cpp`（第 32–34、19、24、28 行）

```cpp
void npu_set_run_yet_variable_to_false() {
  npu_run_yet = false;
}
// …
  if (!npu_run_yet) {
// …
    auto res = THPObjectPtr(PyObject_CallMethod(module.get(), "_lazy_init", ""));
// …
    npu_run_yet = true;
```

清除 npu_run_yet 后，如果后续从原生延迟初始化入口进入，就会回调 Python 的 _lazy_init。这是原生入口也需要的保护。本例 worker 直接调用 Python init()，实际执行接着返回标准库。

## 13. 回到 _bootstrap，由 run() 调用用户传入的 worker

`../../../../../tools/python/cpython-3.11.17-linux-aarch64-gnu/lib/python3.11/multiprocessing/process.py`（第 314、103、107–108 行）

```python
                self.run()
# …
    def run(self):
# …
        if self._target:
            self._target(*self._args, **self._kwargs)
```

回调返回后执行 self.run()。Process(target=worker) 保存的 _target 就是 worker，因而下一次 torch.npu.init() 是用户在子进程里发起的。

## 14. worker 再次进入 _lazy_init()，读到回调写入的标志

`torch_npu/npu/__init__.py`（第 261、305–307、319–324 行）

```python
    torch_npu.npu._lazy_init()
# …
    global _initialized, _original_pid, _queued_calls
    if _initialized or hasattr(_tls, 'is_initializing'):
        return
# …
        if _is_internal_in_bad_fork:
            raise RuntimeError(
                "Cannot re-initialize NPU in forked subprocess. To use NPU with "
                "multiprocessing, you must use the 'spawn' start method")

        torch_npu._C._npu_init()
```

前面的回调已经清掉 _initialized，因此快速返回条件不成立；bad-fork 标志使这里在原生 _npu_init() 之前抛错。worker 处理预期异常后正常返回。父进程调用 `join()`，用退出状态检查 worker 是否正常结束。

## 15. 普通 Triton 模板委托上游生成内核文本

`torch_npu/_inductor/codegen/triton.py`（第 904、979–984 行）

```python
class NPUTritonKernel(TritonKernel):
# …
    def codegen_kernel(self, name=None):
        """
        codegen triton kernel without linear and loop
        """

        kernel_src = super().codegen_kernel()
```

前面的直接 worker 到 init() 已经结束。还有一类调用者是加载 Inductor 生成模块的编译 worker。普通 NPU 内核的 codegen_kernel 调用父类生成源码，下面沿生成时的方法查找和加载时的条件判断分两步追踪。

## 16. 上游通过 self 选中普通 NPU 模板的导入代码

`../pytorch/torch/_inductor/codegen/triton.py`（第 8394、8411–8412 行）

```python
    def codegen_kernel(self, name=None) -> str:
        # …
        if name is None:
            code.splice(self.gen_common_triton_imports())
```

父类中的 self 仍是 NPUTritonKernel。调用返回的字符串被写入生成模块；此时没有执行字符串里的判断。

## 17. 普通模板在生成模块的导入段写入 bad-fork 判断

`torch_npu/_inductor/codegen/triton.py`（第 904、911–927 行）

```python
class NPUTritonKernel(TritonKernel):
# …
    @classmethod
    @functools.lru_cache(None)
    def gen_common_triton_imports(cls) -> str:
        imports = IndentedBuffer()
        imports.splice(super().gen_common_triton_imports())
        imports.splice(
            """
            import torch
            import torch_npu
            if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
                torch_npu.npu._initialized = True
            from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
            from torch_npu._inductor.runtime import triton_helpers
            from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math
            """
        )
        return imports.getvalue()
```

编译 worker 执行该模块时，先 import torch_npu，再查询 is_initialized() 和 _is_in_bad_fork()。只有“未初始化且 bad-fork”为真，才把 Python 私有标志 _initialized 置真，让随后触发 _lazy_init 的路径走已有的快速返回。这个赋值不调用 _npu_init，也不清 bad-fork；公共 is_initialized() 仍同时检查 bad-fork。普通用户 worker 没有执行这个生成模块时，仍按前面的保护路径报错。

## 18. 索引内核自己生成源码，也必须插入同一段导入判断

`torch_npu/_inductor/codegen/triton.py`（第 998、2481–2491、1006–1022 行）

```python
class NPUIndexTritonKernel(TritonKernel):
# …
    def codegen_kernel(self, name=None):
        """
        codegen triton kernel with linear and loop
        """

        code = IndentedBuffer()
        size_hints = self.get_size_hints()
        heuristics = self._get_heuristic()
        if name is None:
            code.splice(self.gen_common_triton_imports())

# …
    @classmethod
    @functools.lru_cache(None)
    def gen_common_triton_imports(cls) -> str:
        imports = IndentedBuffer()
        imports.splice(super().gen_common_triton_imports())
        imports.splice(
            """
            import torch
            import torch_npu
            if not torch_npu.npu.is_initialized() and torch_npu.npu._is_in_bad_fork():
                torch_npu.npu._initialized = True
            from torch_npu._inductor.runtime import triton_heuristics as triton_heuristics
            from torch_npu._inductor.runtime import triton_helpers
            from torch_npu._inductor.runtime.triton_helpers import libdevice, extension, math as tl_math
            """
        )
        return imports.getvalue()
```

索引内核覆写了 codegen_kernel 和 gen_common_triton_imports。当 name 为 None，它直接把自己的导入文本加入代码缓冲。两类模板都要在 import torch_npu 与导入 triton_heuristics 之间写入同一判断。验证时分别取得两类方法返回的文本并执行其中的判断，覆盖正常进程和继承已初始化 NPU 的 fork 子进程。
