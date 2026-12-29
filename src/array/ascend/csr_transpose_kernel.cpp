#include "kernel_operator.h"
using namespace AscendC;

template <typename T>
__aicore__ GlobalTensor<T> Global(GM_ADDR address) {
  GlobalTensor<T> value;
  value.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
  return value;
}

template <typename T>
__aicore__ void CopyIn(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t offset,
                       uint32_t count) {
  DataCopyPad(dst, src[offset], DataCopyExtParams{1, count * sizeof(T), 0, 0, 0},
              DataCopyPadExtParams<T>{false, 0, 0, 0});
  SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
}

template <typename T>
__aicore__ void CopyOut(GlobalTensor<T> dst, uint64_t offset,
                        LocalTensor<T> src, uint32_t count) {
  SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
  DataCopyPad(dst[offset], src,
              DataCopyExtParams{1, count * sizeof(T), 0, 0, 0});
  SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
}

template <typename Id, typename Count>
__aicore__ void CountColumns(GM_ADDR indices, GM_ADDR counts, uint64_t nnz,
                             uint64_t first, uint32_t cols) {
  const uint32_t stride = (cols + 7) / 8 * 8;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, stride * sizeof(Count));
  auto hist = buffer.Get<Count>();
  for (uint32_t c = 0; c < stride; ++c) hist.SetValue(c, 0);
  auto input = Global<Id>(indices);
  const uint64_t chunk = ((nnz + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  const uint64_t begin = GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  for (uint64_t edge = begin; edge < end; ++edge) {
    const uint64_t col = input.GetValue(edge);
    if (col >= first && col - first < cols)
      hist.SetValue(col - first, hist.GetValue(col - first) + 1);
  }
  CopyOut(Global<Count>(counts), GetBlockIdx() * stride, hist, stride);
}

template <typename Id, typename Count>
__aicore__ void Prefix(GM_ADDR counts, GM_ADDR offsets, GM_ADDR outptr,
                        GM_ADDR carry, uint32_t blocks, uint64_t first,
                        uint32_t cols) {
  if (GetBlockIdx()) return;
  constexpr uint32_t tile = 128;
  const uint32_t stride = (cols + 7) / 8 * 8;
  auto input = Global<Count>(counts);
  auto output = Global<Count>(offsets);
  auto ptr = Global<Id>(outptr);
  auto state = Global<Count>(carry);
  TPipe pipe;
  TBuf<TPosition::VECCALC> positions_buf, ptr_buf, state_buf;
  pipe.InitBuffer(positions_buf, blocks * tile * sizeof(Count));
  pipe.InitBuffer(ptr_buf, (tile + 8) * sizeof(Id));
  pipe.InitBuffer(state_buf, 32);
  auto positions = positions_buf.Get<Count>();
  auto pointers = ptr_buf.Get<Id>();
  auto local_state = state_buf.Get<Count>();
  Count cursor = first ? state.GetValue(0) : 0;
  for (uint32_t start = 0; start < cols; start += tile) {
    const uint32_t n = cols - start < tile ? cols - start : tile;
    for (uint32_t i = 0; i < n; ++i) {
      pointers.SetValue(i, static_cast<Id>(cursor));
      for (uint32_t b = 0; b < blocks; ++b) {
        positions.SetValue(b * tile + i, cursor);
        cursor += input.GetValue(b * stride + start + i);
      }
    }
    CopyOut(ptr, first + start, pointers, n);
    for (uint32_t b = 0; b < blocks; ++b)
      CopyOut(output, b * stride + start, positions[b * tile], n);
  }
  pointers.SetValue(0, static_cast<Id>(cursor));
  CopyOut(ptr, first + cols, pointers, 1);
  local_state.SetValue(0, cursor);
  CopyOut(state, 0, local_state, 1);
}

template <typename Id, typename Count>
__aicore__ void Scatter(GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR offsets,
                        GM_ADDR outidx, GM_ADDR outdata, uint64_t rows,
                        uint64_t nnz, uint64_t first, uint32_t cols,
                        uint32_t has_data) {
  if (GetBlockIdx()) return;
  const uint32_t stride = (cols + 7) / 8 * 8;
  auto pointers = Global<Id>(ptr), columns = Global<Id>(idx);
  auto ids = Global<Id>(data), starts = Global<Count>(offsets);
  auto result_rows = Global<Id>(outidx), result_ids = Global<Id>(outdata);
  TPipe pipe;
  TBuf<TPosition::VECCALC> positions_buf, row_buf, id_buf;
  pipe.InitBuffer(positions_buf, stride * sizeof(Count));
  pipe.InitBuffer(row_buf, 32);
  pipe.InitBuffer(id_buf, 32);
  auto positions = positions_buf.Get<Count>();
  auto local_row = row_buf.Get<Id>(), local_id = id_buf.Get<Id>();
  const uint64_t chunk = ((nnz + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  for (uint32_t b = 0; b < GetBlockNum(); ++b) {
    const uint64_t begin = b * chunk;
    if (begin >= nnz) break;
    const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
    CopyIn(positions, starts, b * stride, stride);
    uint64_t lo = 0, hi = rows;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      if (static_cast<uint64_t>(pointers.GetValue(mid + 1)) <= begin) lo = mid + 1;
      else hi = mid;
    }
    uint64_t row = lo;
    for (uint64_t edge = begin; edge < end; ++edge) {
      while (row + 1 < rows && static_cast<uint64_t>(pointers.GetValue(row + 1)) <= edge)
        ++row;
      const uint64_t col = columns.GetValue(edge);
      if (col < first || col - first >= cols) continue;
      const uint32_t c = col - first;
      const Count target = positions.GetValue(c);
      positions.SetValue(c, target + 1);
      local_row.SetValue(0, static_cast<Id>(row));
      local_id.SetValue(0, has_data ? ids.GetValue(edge) : static_cast<Id>(edge));
      CopyOut(result_rows, target, local_row, 1);
      CopyOut(result_ids, target, local_id, 1);
    }
  }
}

template <typename Id>
__aicore__ void Zero(GM_ADDR outptr, uint64_t size) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, 256 * sizeof(Id));
  auto zeros = buffer.Get<Id>();
  for (uint32_t i = 0; i < 256; ++i) zeros.SetValue(i, 0);
  const uint64_t chunk = ((size + GetBlockNum() - 1) / GetBlockNum() + 255) / 256 * 256;
  const uint64_t begin = GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < size ? begin + chunk : size;
  for (uint64_t at = begin; at < end; at += 256)
    CopyOut(Global<Id>(outptr), at, zeros, end - at < 256 ? end - at : 256);
}

#define TRANSPOSE_ENTRY(SUFFIX, ID, COUNT) \
extern "C" __global__ __aicore__ void csr_transpose_count_##SUFFIX( \
    GM_ADDR idx, GM_ADDR counts, uint64_t nnz, uint64_t first, uint32_t cols) { \
  CountColumns<ID, COUNT>(idx, counts, nnz, first, cols); \
} \
extern "C" __global__ __aicore__ void csr_transpose_prefix_##SUFFIX( \
    GM_ADDR counts, GM_ADDR offsets, GM_ADDR outptr, GM_ADDR carry, \
    uint32_t blocks, uint64_t first, uint32_t cols) { \
  Prefix<ID, COUNT>(counts, offsets, outptr, carry, blocks, first, cols); \
} \
extern "C" __global__ __aicore__ void csr_transpose_scatter_##SUFFIX( \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR offsets, GM_ADDR outidx, \
    GM_ADDR outdata, uint64_t rows, uint64_t nnz, uint64_t first, \
    uint32_t cols, uint32_t has_data) { \
  Scatter<ID, COUNT>(ptr, idx, data, offsets, outidx, outdata, rows, nnz, first, cols, has_data); \
} \
extern "C" __global__ __aicore__ void csr_transpose_zero_##SUFFIX( \
    GM_ADDR outptr, uint64_t size) { Zero<ID>(outptr, size); }
TRANSPOSE_ENTRY(int32, int32_t, int32_t)
TRANSPOSE_ENTRY(int64_wide, int64_t, int64_t)
#undef TRANSPOSE_ENTRY
extern "C" __global__ __aicore__ void csr_transpose_zero_int64(
    GM_ADDR outptr, uint64_t size) { Zero<int64_t>(outptr, size); }
