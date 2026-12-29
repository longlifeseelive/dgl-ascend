#include "kernel_operator.h"
using namespace AscendC;

template <typename T, bool Ordered>
__aicore__ void Convert(GM_ADDR ptr, GM_ADDR idx, GM_ADDR ids, GM_ADDR row_out,
                        GM_ADDR col_out, uint64_t rows, uint64_t nnz) {
  if (GetBlockIdx() || !nnz) return;
  GlobalTensor<T> pointers, columns, data, output_rows, output_cols;
  pointers.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  columns.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(idx));
  data.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ids));
  output_rows.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(row_out));
  if constexpr (Ordered) output_cols.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(col_out));
  TPipe pipe;
  TBuf<TPosition::VECCALC> row_buf, col_buf, scalar_buf;
  pipe.InitBuffer(row_buf, 256 * sizeof(T));
  auto local_rows = row_buf.Get<T>();
  if constexpr (Ordered) {
    pipe.InitBuffer(col_buf, 32);
    pipe.InitBuffer(scalar_buf, 32);
  }
  uint64_t row = 0;
  uint64_t end = pointers.GetValue(1);
  for (uint64_t base = 0; base < nnz; base += 256) {
    const uint32_t count = nnz - base < 256 ? nnz - base : 256;
    for (uint32_t i = 0; i < count; ++i) {
      while (base + i >= end && row + 1 < rows) end = pointers.GetValue(++row + 1);
      local_rows.SetValue(i, static_cast<T>(row));
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    if constexpr (Ordered) {
      auto local_col = col_buf.Get<T>();
      auto local_row = scalar_buf.Get<T>();
      for (uint32_t i = 0; i < count; ++i) {
        const uint64_t dst = static_cast<uint64_t>(data.GetValue(base + i));
        local_row.SetValue(0, local_rows.GetValue(i));
        local_col.SetValue(0, columns.GetValue(base + i));
        SetFlag<HardEvent::S_MTE3>(1);
        WaitFlag<HardEvent::S_MTE3>(1);
        DataCopyPad(output_rows[dst], local_row,
                    DataCopyExtParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0});
        DataCopyPad(output_cols[dst], local_col,
                    DataCopyExtParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_S>(1);
        WaitFlag<HardEvent::MTE3_S>(1);
      }
    } else {
      DataCopyPad(output_rows[base], local_rows,
                  DataCopyExtParams{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0});
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
  }
}

#define COO_ENTRY(NAME, T, ORDERED) \
extern "C" __global__ __aicore__ void NAME(GM_ADDR ptr, GM_ADDR idx, GM_ADDR ids, \
    GM_ADDR rows, GM_ADDR cols, uint64_t num_rows, uint64_t nnz) { \
  Convert<T, ORDERED>(ptr, idx, ids, rows, cols, num_rows, nnz); \
}
COO_ENTRY(csr_to_coo_int32, int32_t, false)
COO_ENTRY(csr_to_coo_int64, int64_t, false)
COO_ENTRY(csr_to_coo_order_int32, int32_t, true)
COO_ENTRY(csr_to_coo_order_int64, int64_t, true)
#undef COO_ENTRY
