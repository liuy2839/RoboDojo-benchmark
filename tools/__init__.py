"""离线工具：无 Isaac 的协议冒烟（stub 环境）。

- ``stub_env.StubAdapter``   实现 BenchmarkAdapter 的假环境
- ``autorun_stub``           stub 版 autorun 入口

真评测仍然走仓库根的 ``main.py``；这里只用来在没 GPU 的机器上验证 dora/握手/锁步。
"""

from __future__ import annotations
