# Ascend CSR 算子的 DGL 调用桥接与性能验证

**本次结论**　按仓库默认接口计时，18 个场景中达到 A100 性能 0.8 倍的场景从 9 个增加到 18 个。最低为 0.902×。36 项功能测试全部通过。

## 目标与测试口径

按每个场景分别验收。性能倍数等于 A100 平均耗时除以 Ascend 平均耗时，达到 0.8× 要求 Ascend 每次调用耗时不超过 A100 耗时的 1.25 倍。

- 基线来自用户提供的 `dgl性能测试结果.md`，本次未重测 A100。Ascend 设备为 910B2，使用 Conda 环境 `dgl`，设备 `npu:0`，性能输入为 int32。
- 改动前后都使用仓库 `tests/ascend/test_csr_*_npu.py` 中的默认性能入口。每场景每轮预热 20 次、计时 100 次，取三轮算术平均值。沿用测试中的同步、构图和缓存规则，需要首次物化格式的场景逐次使用独立图。
- CSRToCOO 走 `edges(order=None)` 或 `adj_tensors("coo")`。CSRTranspose 走 `adj_tensors("csc")`。CSRGetData 走图索引的 `edge_ids_one` 或 `_csrmask`。CSRGetDataAndIndices 走 `edge_ids(return_uv=True)`。这些入口的层级不同，表中的倍数仅适用于对应测试。
- 两组结果采用同一套已优化的 AscendC Kernel。桥接前使用原有 Python 调用链。桥接后改动 Python 分发和对应 Host 入口。未修改测试、A100 基线或全局同步策略。

## 仅修改 Host 和 Kernel 为什么无法全部达标

### 进入算子前的节点校验已经超时

原先 `DGLGraph.edge_ids` 对源、目标节点各执行一次 `has_nodes`、求和、取回标量并检查数量，随后才调用 `edge_ids_all`。在相同输入上单独计时这两组校验，得到下表。单位为毫秒每次，校验列为三轮均值。

| CSRGetDataAndIndices 场景 | 原接口总耗时 | 仅前置校验 | 0.8× 允许的总耗时 |
|---|---:|---:|---:|
| 典型批量 | 8.5145 | 7.1818 | 1.5490 |
| 乱序 | 6.3543 | 4.7558 | 1.0922 |
| 采样 | 8.1814 | 6.6310 | 1.3367 |

即使把进入 C++ 查询算子之后的耗时降至零，三项校验仍分别超过整次调用的预算。只有在上层选择能自行验证索引的入口，才可以消除这部分重复工作。

### 多次跨语言调用与同步

原图接口通过 DGL FFI 在 Tensor 和 NDArray 之间转换，部分返回值还需要逐个访问。当前 [Python FFI](../../../python/dgl/_ffi/base.py) 的 `_AscendStreamFuncWrapper` 在调用底层函数前执行 `_bridge_ascend_stream()`，默认同步 NPU，以保护不同流上的生产者。实测空闲时一次约 28 微秒。采样子图不重排的一次调用观察到 11 次该函数调用，典型 EID 查询 7 次，典型权重查询 5 次。在独立进程用 `sys.setprofile` 统计同一函数，预热 10 次、观察 20 次调用，桥接后这三个场景每次进入该 Python 同步函数的次数均为 0。Host 仍会等待生产者和输出完成。同步开销随负载变化，次数乘以空闲耗时只能用于估算。

| 桥接前的代表场景 | 原测试入口 ms | 设备任务合计 ms | 独立 Tensor 入口 ms | 0.8× 上限 ms |
|---|---:|---:|---:|---:|
| CSRToCOO 采样不重排 | 0.8055 | 0.0131 | 0.0936 | 0.2761 |
| CSRGetData 典型 EID | 0.7157 | 0.1455 | 0.2195 | 0.3258 |
| CSRGetData 典型权重 | 0.6111 | 0.1697 | 0.2424 | 0.3713 |
| CSRGetDataAndIndices 典型 | 8.5145 | 0.2548 | 0.3403 | 1.5490 |

设备列取自独立的 `msprof` 采样，预热 5 次、计时 20 次，按调用汇总 CSR 设备任务。独立 Tensor 列单独调用已有 Torch 入口。两列用于定位开销，不计入验收，也不能直接相加得到接口耗时。采样子图不重排需要缩短约 0.53 ms，而设备任务合计约 0.013 ms，继续优化搬运和计算无法补足这一差额。

## 外部文件与修改理由

路径均相对于仓库根目录。

| 算子目录以外的文件 | 改动 | 为什么需要在这里改 |
|---|---|---|
| [python/dgl/heterograph.py](../../../python/dgl/heterograph.py) | 在 `edge_ids(return_uv=True)` 中保留 `prepare_tensor`，非空 NPU 查询先尝试自带边界校验的 CSR 入口 | 两次节点检查发生在进入图索引之前，只改图索引层仍会支付前置校验成本 |
| [python/dgl/heterograph_index.py](../../../python/dgl/heterograph_index.py) | 为无序边枚举、COO 物化、EID 查询和全部匹配边查询接入可选的 Torch 图入口 | 这一层持有图句柄和关系编号，可以一次传递图与查询、一次取回所有输出，减少 NDArray 转换和按分量取值 |
| [python/dgl/_sparse_ops.py](../../../python/dgl/_sparse_ops.py) | 在 `_csrmask` 使用已有的权重查询入口 | 权重查询直接调用 `_CAPI_DGLCSRMask`，不会经过 `edge_ids_one`，仅改图索引层无法覆盖该场景 |

## 算子内部的配合与兼容性

- [csr_to_coo.cc](../../../src/array/ascend/csr_to_coo.cc) 增加 `_csr_to_coo_graph`。原始 Tensor 接口需要先取得全部 CSR 数组，图入口可以直接读取已存在的 CSR。请求 COO 物化时通过 DGL 的 `GetCOOMatrix` 保留格式缓存和转置语义。无序枚举时复用原来的 `Launch`，直接写行号，并在同一条流上复制列号和 EID。输出由 Torch 持有，完成同步后才返回。
- [csr_get_data.cc](../../../src/array/ascend/csr_get_data.cc) 增加可拒绝不兼容图格式的 `_try_csr_eids`，复用 `LookupTensorResult`。权重查询复用 `_try_csr_get_data_mask`，要求输入图已具备 CSR、查询图已具备 COO。需要梯度且启用了梯度计算时保留原有路径。
- [csr_get_data_and_indices.cc](../../../src/array/ascend/csr_get_data_and_indices.cc) 复用现有图入口。Kernel 在读取行指针之前校验行列范围，记录首个非法查询，Host 将错误向上传递。空广播不消费查询，需要继续走原有逐输入校验。格式或布局不支持时回到 DGL 原路径。
- Torch 入口只负责图访问、参数校验、内存所有权和调度。标准 DGL C++ 接口仍然保留，计算仍由各自独立的 Kernel 完成。桥接没有按图规模、样例名称、度分布或命中率选择分支。
- 保留跨流生产者同步和返回前的设备完成保证。缺少可选 Torch 注册时走原有接口，实际执行出错时向上抛出 DGL 异常。未修改 `python/dgl/_ffi/base.py`，也未关闭设备同步。

CSRTranspose 的六项基线均已达标，继续使用原有的 DGL 转置路径，未新增对应桥接。表中该算子两次实测的变化反映运行波动。

## 端到端测试结果

以 0.8× 为门槛，达标场景从 **9/18** 提高到 **18/18**。三轮的 54 个单轮均值也都达标。余量最小的是 CSRGetData 的采样权重查询，三轮均值 0.273495 ms，上限 0.308385 ms。设备负载和同步延迟会影响结果，本次数据仅代表当前环境。

| 算子 | 测试场景 | A100 ms | 桥接前 ms | 桥接后 ms | 桥接前倍数 | 桥接后倍数 |
|---|---|---:|---:|---:|---:|---:|
| CSRToCOO | `valid_reverse_true` | 2.862980 | 1.661829 | 0.224247 | 1.723× | 12.767× |
| CSRToCOO | `typical_false` | 0.413758 | 0.806187 | 0.137714 | 0.513× | 3.004× |
| CSRToCOO | `typical_true` | 3.082870 | 3.646815 | 0.737802 | 0.845× | 4.178× |
| CSRToCOO | `sampled_subgraph_false` | 0.220875 | 0.805514 | 0.125160 | 0.274× | 1.765× |
| CSRToCOO | `sampled_subgraph_true` | 3.392270 | 1.580118 | 0.255360 | 2.147× | 13.284× |
| CSRTranspose | `long_tail_no_data` | 2.656580 | 2.202178 | 2.319107 | 1.206× | 1.146× |
| CSRTranspose | `long_tail_with_data` | 2.871920 | 2.360946 | 2.435701 | 1.216× | 1.179× |
| CSRTranspose | `square_no_data` | 2.122950 | 1.573699 | 1.669538 | 1.349× | 1.272× |
| CSRTranspose | `square_with_data` | 1.905390 | 1.592964 | 1.704634 | 1.196× | 1.118× |
| CSRTranspose | `sampled_no_data` | 1.601890 | 1.636555 | 1.738727 | 0.979× | 0.921× |
| CSRTranspose | `sampled_with_data` | 2.286970 | 1.660382 | 1.762904 | 1.377× | 1.297× |
| CSRGetData | `typical_eids` | 0.260647 | 0.715663 | 0.233292 | 0.364× | 1.117× |
| CSRGetData | `typical_f32` | 0.297075 | 0.611082 | 0.282587 | 0.486× | 1.051× |
| CSRGetData | `sampled_f32` | 0.246708 | 0.605144 | 0.273495 | 0.408× | 0.902× |
| CSRGetData | `square_f32` | 0.266096 | 0.534983 | 0.205581 | 0.497× | 1.294× |
| CSRGetDataAndIndices | `typical` | 1.239220 | 8.514510 | 0.805895 | 0.146× | 1.538× |
| CSRGetDataAndIndices | `unsorted` | 0.873748 | 6.354271 | 0.716621 | 0.138× | 1.219× |
| CSRGetDataAndIndices | `sampled` | 1.069330 | 8.181357 | 0.788505 | 0.131× | 1.356× |

## 正确性与回退验证

最终构建运行四个测试模块的全部 36 项单元测试，36 项通过，0 项跳过。显式开启了 CSRTranspose 和 CSRGetDataAndIndices 的 `LARGE_INT64` 选项，实际执行了两项使用约 32 GiB 显存、行数超过 uint32 上限的测试。测试还覆盖空输入、广播、平行边、非连续张量、异构关系、格式缓存、跨流读写、输出生命周期和 CSRMask 自动求导。

额外用 int32 和 int64 分别对比桥接及强制回退时的 EID、权重和全部匹配边结果，逐元素一致。越界查询抛出 `DGLError`，随后合法查询仍能得到正确结果。强制回退仅用于独立的功能检查，未用于性能测试。

## 复测方法

使用已配置 CANN、torch_npu 和 DGL 动态库路径的终端。按项目原有 Ascend 配置重新编译 `libdgl.so`，确保启用 `DGL_USE_PYTORCH_NPU_STREAM` 并加载本次构建产物。以下命令从仓库根目录运行，可复现三轮计时。脚本调用测试模块原有的默认入口，不传 `native` 选项。

```bash
conda activate dgl
PYTHONPATH="$PWD/python:$PWD/tests/ascend:$PYTHONPATH" python - <<'PY'
import importlib
import statistics
import torch
import dgl

print(dgl.__file__)
torch.npu.set_device("npu:0")
ops = ["to_coo", "transpose", "get_data", "get_data_and_indices"]
modules = [importlib.import_module(f"test_csr_{op}_npu") for op in ops]
times = {}
for _ in range(3):
    for module in modules:
        for case in module.PERFORMANCE_CASES:
            ms = module._run_performance_case(case, 20, 100)
            times.setdefault((module.__name__, case), []).append(ms)
for case, values in times.items():
    print(*case, statistics.mean(values))
PY
```
