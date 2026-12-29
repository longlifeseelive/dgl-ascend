// Host分配转置结果并依次启动计数、前缀和及写回阶段。
#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "../../graph/heterograph.h"
#endif
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <tuple>
#include <dgl/array.h>
#include <dmlc/logging.h>
#include "../array_op.h"
#ifdef DGL_USE_PYTORCH_NPU_STREAM
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#endif
#ifdef DGL_USE_ASCEND
#include <acl/acl.h>
extern "C" aclError aclrtGetDeviceInfo(uint32_t, aclrtDevAttr, int64_t*);
namespace dgl::runtime {
aclrtStream getCurrentAscendStream();
}
#endif
namespace dgl::aten::impl::csr_transpose_host {
constexpr int64_t kPrefixBytes = 512;
#ifdef DGL_USE_PYTORCH_NPU_STREAM
std::unique_ptr<NDArray::Container> VectorContainer(
    void* data, int64_t size, DGLDataType dtype, DGLContext ctx) {
  auto c = std::make_unique<NDArray::Container>();
  c->dl_tensor.data = data;
  c->dl_tensor.ctx = ctx;
  c->dl_tensor.dtype = dtype;
  c->dl_tensor.ndim = 1;
  c->dl_tensor.shape = new int64_t[1]{size};
  return c;
}
at::Tensor NewTensor(int64_t size, const at::TensorOptions& options,
                            int64_t element_bytes, const char* op) {
  const int64_t offset = kPrefixBytes / element_bytes;
  TORCH_CHECK(size <= std::numeric_limits<int64_t>::max() - offset,
              op, " output size overflow");
  auto tensor = at::empty({size + offset}, options);
  tensor.unsafeGetTensorImpl()->set_sizes_and_strides(c10::IntArrayRef{size}, {1}, offset);
  return tensor;
}
HeteroGraphPtr GraphOwner(int64_t handle) {
  if (!handle) return {};
  const auto* holder = reinterpret_cast<const std::shared_ptr<runtime::Object>*>(
      static_cast<uintptr_t>(handle));
  return std::dynamic_pointer_cast<BaseHeteroGraph>(*holder);
}
std::shared_ptr<UnitGraph> Relation(const HeteroGraphPtr& graph,
                                           int64_t etype) {
  if (!graph || etype < 0 || static_cast<uint64_t>(etype) >= graph->NumEdgeTypes()) return {};
  if (auto unit = std::dynamic_pointer_cast<UnitGraph>(graph)) return unit;
  if (auto hetero = std::dynamic_pointer_cast<HeteroGraph>(graph)) {
    return std::dynamic_pointer_cast<UnitGraph>(
        hetero->GetRelationGraph(static_cast<dgl_type_t>(etype)));
  }
  return {};
}
#endif
NDArray NewArray(int64_t size, DGLDataType dtype, DGLContext ctx) {
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  const c10::Device device(c10::DeviceType::PrivateUse1, ctx.device_id);
  auto* allocator = c10_npu::NPUCachingAllocator::get();
  if (!allocator->initialized()) {
    at::empty({0}, at::TensorOptions().device(device).dtype(at::kByte));
  }
  const c10_npu::NPUGuard guard(device);
  auto owner = std::make_unique<c10::DataPtr>(
      allocator->allocate(static_cast<size_t>(size) * (dtype.bits / 8) + kPrefixBytes));
  auto c = VectorContainer(static_cast<char*>(owner->get()) + kPrefixBytes,
                           size, dtype, ctx);
  c->manager_ctx = owner.release();
  c->deleter = [](NDArray::Container* self) {
    delete static_cast<c10::DataPtr*>(self->manager_ctx);
    delete[] self->dl_tensor.shape;
    delete self;
  };
  return NDArray(c.release());
#else
  return NDArray::Empty({size}, dtype, ctx);
#endif
}
#ifdef DGL_USE_ASCEND
aclrtStream CurrentStream(DGLContext ctx) {
  int32_t device = -1;
  CHECK_EQ(aclrtGetDevice(&device), ACL_SUCCESS);
  if (device != ctx.device_id) {
    CHECK_EQ(aclrtSetDevice(ctx.device_id), ACL_SUCCESS);
  }
  return runtime::getCurrentAscendStream();
}
int64_t VectorCores(DGLContext ctx) {
  static thread_local int device = -1;
  static thread_local int64_t cores = 40;
  if (device != ctx.device_id) {
    if (aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) !=
            ACL_SUCCESS || cores <= 0) {
      cores = 40;
    }
    device = ctx.device_id;
  }
  return cores;
}
uint32_t BlockCount(DGLContext ctx, uint64_t work, uint32_t grain,
                           uint32_t limit = 4096) {
  const int64_t reported = VectorCores(ctx);
  const uint32_t cores = std::min<int64_t>(limit, reported > 4096 ? 40 : reported);
  return static_cast<uint32_t>(std::min<uint64_t>(cores, (work + grain - 1) / grain));
}
#endif
}
#ifdef DGL_USE_ASCEND
#define TRANSPOSE_ACL(call) CHECK_EQ((call), ACL_SUCCESS)
#include "aclrtlaunch_csr_transpose_count_int32.h"
#include "aclrtlaunch_csr_transpose_count_int64_wide.h"
#include "aclrtlaunch_csr_transpose_prefix_int32.h"
#include "aclrtlaunch_csr_transpose_prefix_int64_wide.h"
#include "aclrtlaunch_csr_transpose_scatter_int32.h"
#include "aclrtlaunch_csr_transpose_scatter_int64_wide.h"
#include "aclrtlaunch_csr_transpose_zero_int32.h"
#include "aclrtlaunch_csr_transpose_zero_int64.h"
#endif
namespace dgl {
namespace aten {
namespace impl {
namespace {
#ifdef DGL_USE_ASCEND
struct TransposeKernels {
  decltype(&aclrtlaunch_csr_transpose_count_int32) count;
  decltype(&aclrtlaunch_csr_transpose_prefix_int32) prefix;
  decltype(&aclrtlaunch_csr_transpose_scatter_int32) scatter;
};
constexpr TransposeKernels kInt32{
    aclrtlaunch_csr_transpose_count_int32,
    aclrtlaunch_csr_transpose_prefix_int32, aclrtlaunch_csr_transpose_scatter_int32};
constexpr TransposeKernels kInt64{
    aclrtlaunch_csr_transpose_count_int64_wide,
    aclrtlaunch_csr_transpose_prefix_int64_wide, aclrtlaunch_csr_transpose_scatter_int64_wide};
#endif
#ifdef DGL_USE_PYTORCH_NPU_STREAM
// 释放转置输出持有的 Torch 张量及 DGL 描述。
void DeleteTransposeTensor(NDArray::Container* container) {
  delete static_cast<at::Tensor*>(container->manager_ctx);
  delete[] container->dl_tensor.shape;
  delete container;
}
const at::Tensor* TransposeTensorOwner(const NDArray& array) {
  if (!array.defined()) return nullptr;
  const auto* container = reinterpret_cast<const NDArray::Container*>(array.operator->());
  if (container->deleter != DeleteTransposeTensor) return nullptr;
  return static_cast<const at::Tensor*>(container->manager_ctx);
}
#endif
// 分配转置数组，并在需要时保留 Torch 所有权。
NDArray NewTransposeArray(int64_t size, DGLDataType dtype, DGLContext ctx,
                          bool output = false) {
  CHECK_GE(size, 0);
  CHECK_LE(static_cast<uint64_t>(size),
           (std::numeric_limits<size_t>::max() - csr_transpose_host::kPrefixBytes) / (dtype.bits / 8))
      << "CSRTranspose allocation size overflow";
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  const c10::Device device(c10::DeviceType::PrivateUse1, ctx.device_id);
  if (output) {
    const auto options = at::TensorOptions().device(device).dtype(
        dtype.bits == 32 ? at::kInt : at::kLong);
    auto tensor = std::make_unique<at::Tensor>(
        csr_transpose_host::NewTensor(size, options, dtype.bits / 8, "CSRTranspose"));
    auto container = csr_transpose_host::VectorContainer(tensor->data_ptr(), size, dtype, ctx);
    container->manager_ctx = tensor.release();
    container->deleter = DeleteTransposeTensor;
    return NDArray(container.release());
  }
#endif
  return csr_transpose_host::NewArray(size, dtype, ctx);
}
// 先统计转置列，再做前缀和并按目标行写出边。
template <typename IdType>
CSRMatrix Transpose(CSRMatrix csr) {
#ifdef DGL_USE_ASCEND
#ifdef DGL_USE_PYTORCH_NPU_STREAM
  RECORD_FUNCTION("dgl::CSRTranspose[Ascend]", std::vector<c10::IValue>());
#endif
  const auto ctx = csr.indptr->ctx;
  const int64_t nnz = csr.indices->shape[0];
  CHECK_LE(nnz, std::numeric_limits<IdType>::max());
  CHECK_LE(csr.num_rows, std::numeric_limits<IdType>::max());
  CHECK_LE(csr.num_cols, std::numeric_limits<IdType>::max());
  CHECK_LT(csr.num_cols, std::numeric_limits<int64_t>::max())
      << "CSRTranspose indptr length overflow";
  auto ptr = NewTransposeArray(csr.num_cols + 1, csr.indptr->dtype, ctx, true);
  auto idx = NewTransposeArray(nnz, csr.indices->dtype, ctx, true);
  auto data = NewTransposeArray(nnz, csr.indices->dtype, ctx, true);
  CHECK(!nnz || (csr.num_rows > 0 && csr.num_cols > 0));
  auto stream = csr_transpose_host::CurrentStream(ctx);
  const auto zero = sizeof(IdType) == 4 ? aclrtlaunch_csr_transpose_zero_int32
                                        : aclrtlaunch_csr_transpose_zero_int64;
  TRANSPOSE_ACL(zero(csr_transpose_host::BlockCount(ctx, csr.num_cols + 1, 2048),
                     stream, ptr->data, csr.num_cols + 1));
  const uint32_t cores = 1;
  const uint32_t band = 8192;
  const uint32_t max_cols = std::min<int64_t>(csr.num_cols, band);
  const uint32_t max_stride = (max_cols + 7) / 8 * 8;
  DGLDataType count_type{kDGLInt, static_cast<uint8_t>(sizeof(IdType) * 8), 1};
  auto counts = NewTransposeArray((cores + 1) * max_stride, count_type, ctx);
  auto offsets = NewTransposeArray(cores * max_stride, count_type, ctx);
  auto carry = NewTransposeArray(8, count_type, ctx);
  const auto& kernels = sizeof(IdType) == 4 ? kInt32 : kInt64;
  const bool has_data = CSRHasData(csr);
  void* input_data = has_data ? csr.data->data : csr.indices->data;
  // 按列带处理，避免为全部列同时保留计数工作区。
  for (uint64_t first = 0; nnz && first < static_cast<uint64_t>(csr.num_cols);
       first += band) {
    const uint32_t cols = std::min<uint64_t>(band, csr.num_cols - first);
    TRANSPOSE_ACL(kernels.count(cores, stream, csr.indices->data, counts->data,
                                nnz, first, cols));
    TRANSPOSE_ACL(kernels.prefix(1, stream, counts->data, offsets->data,
                                 ptr->data, carry->data, cores, first, cols));
    // 依据写出偏移将原边写到转置后的列号和数据数组。
    TRANSPOSE_ACL(kernels.scatter(cores, stream, csr.indptr->data, csr.indices->data,
                                  input_data, offsets->data, idx->data, data->data,
                                  csr.num_rows, nnz, first, cols, has_data));
  }
  TRANSPOSE_ACL(aclrtSynchronizeStream(stream));
  return CSRMatrix(csr.num_cols, csr.num_rows, ptr, idx, data, true);
#else
  LOG(FATAL) << "Ascend support is not compiled.";
  return {};
#endif
}
}
template <>
CSRMatrix CSRTranspose<kDGLAscend, int32_t>(CSRMatrix csr) {
  return Transpose<int32_t>(csr);
}
template <>
CSRMatrix CSRTranspose<kDGLAscend, int64_t>(CSRMatrix csr) {
  return Transpose<int64_t>(csr);
}
#ifdef DGL_USE_PYTORCH_NPU_STREAM
namespace graph_entry {
// 提供 DGL 标准入口或复用已物化图格式。
std::tuple<std::vector<at::Tensor>, int64_t, int64_t> CSRTranspose(
    int64_t handle, int64_t etype, bool transpose) {
  using Result = std::tuple<std::vector<at::Tensor>, int64_t, int64_t>;
  auto graph = csr_transpose_host::GraphOwner(handle);
  if (!graph || graph->Context().device_type != kDGLAscend) return {};
  auto unit = csr_transpose_host::Relation(graph, etype);
  const auto target = transpose ? CSC_CODE : CSR_CODE;
  const auto source = transpose ? CSR_CODE : CSC_CODE;
  if (!unit || !(unit->GetAllowedFormats() & target)) return {};
  const auto formats = unit->GetCreatedFormats();
  const bool materialize = !(formats & target);
  if (materialize && (!(formats & source) || (formats & COO_CODE)))
    return {};
  const c10_npu::NPUGuard guard(
      c10::Device(c10::DeviceType::PrivateUse1, graph->Context().device_id));
  if (materialize) {
    TORCH_CHECK(c10_npu::npuSynchronizeDevice(true),
                "CSRTranspose producer synchronization failed");
  }
  const auto csr = transpose ? unit->GetCSCMatrix(0) : unit->GetCSRMatrix(0);
  std::vector<at::Tensor> result;
  for (const auto& array : {csr.indptr, csr.indices, csr.data}) {
    const auto* tensor = TransposeTensorOwner(array);
    if (!tensor) return {};
    result.push_back(tensor->alias());
  }
  if (!materialize) {
    TORCH_CHECK(c10_npu::npuSynchronizeDevice(true),
                "CSRTranspose producer synchronization failed");
  }
  return Result(std::move(result), csr.num_rows, csr.num_cols);
}
}
#endif
}
}
}
#ifdef DGL_USE_PYTORCH_NPU_STREAM
TORCH_LIBRARY_FRAGMENT(dgl_ascend, m) {
  m.def(torch::schema(
      "_try_csr_transpose_graph(int graph_handle, int etype, bool transpose) "
      "-> (Tensor[], int, int)", c10::AliasAnalysisKind::CONSERVATIVE),
      TORCH_FN(dgl::aten::impl::graph_entry::CSRTranspose));
}
#endif
