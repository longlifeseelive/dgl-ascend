#include "kernel_operator.h"
using namespace AscendC;

template <typename Id, typename Out, bool Weighted>
__aicore__ void Lookup(GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows,
                       GM_ADDR cols, GM_ADDR weights, GM_ADDR output,
                       uint32_t num_rows, uint64_t num_cols, uint64_t count,
                       uint32_t row_stride, uint32_t col_stride,
                       uint32_t has_data, uint64_t filler) {
  GlobalTensor<Id> p, j, ids, r, c;
  GlobalTensor<Out> w, out;
  p.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(ptr));
  j.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(idx));
  ids.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(data));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(rows));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ Id*>(cols));
  if constexpr (Weighted) w.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(weights));
  out.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(output));
  TPipe pipe;
  TBuf<TPosition::VECCALC> result_buf;
  pipe.InitBuffer(result_buf, 256 * sizeof(Out));
  auto result = result_buf.Get<Out>();
  const uint64_t chunk = ((count + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  const uint64_t begin = GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < count ? begin + chunk : count;
  for (uint64_t base = begin; base < end; base += 256) {
    const uint32_t n = end - base < 256 ? end - base : 256;
    for (uint32_t i = 0; i < n; ++i) {
      const Id row = r.GetValue(row_stride ? base + i : 0);
      const Id col = c.GetValue(col_stride ? base + i : 0);
      Id eid = -1;
      if (row >= 0 && static_cast<uint64_t>(row) < num_rows &&
          col >= 0 && static_cast<uint64_t>(col) < num_cols) {
        const uint64_t first = p.GetValue(row), last = p.GetValue(row + 1);
        for (uint64_t edge = first; edge < last; ++edge) {
          if (j.GetValue(edge) == col) { eid = has_data ? ids.GetValue(edge) : edge; break; }
        }
      }
      if constexpr (Weighted) result.SetValue(i, eid < 0 ? static_cast<Out>(filler) : w.GetValue(eid));
      else result.SetValue(i, eid);
    }
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    DataCopyPad(out[base], result, DataCopyExtParams{1, n * static_cast<uint32_t>(sizeof(Out)), 0, 0, 0});
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
  }
}

#define GET_DATA_ENTRY(NAME, ID, OUT, WEIGHTED) \
extern "C" __global__ __aicore__ void NAME( \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows, GM_ADDR cols, \
    GM_ADDR weights, GM_ADDR out, uint32_t num_rows, uint64_t num_cols, \
    uint64_t count, uint32_t row_stride, uint32_t col_stride, \
    uint32_t has_data, uint32_t sorted, uint64_t filler) { \
  Lookup<ID, OUT, WEIGHTED>(ptr, idx, data, rows, cols, weights, out, \
      num_rows, num_cols, count, row_stride, col_stride, has_data, filler); \
}
GET_DATA_ENTRY(csr_get_data_int32, int32_t, int32_t, false)
GET_DATA_ENTRY(csr_get_data_int64, int64_t, int64_t, false)
GET_DATA_ENTRY(csr_get_data_weighted_int32, int32_t, int32_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_int64, int64_t, int32_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_f64_int32, int32_t, int64_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_f64_int64, int64_t, int64_t, true)
#undef GET_DATA_ENTRY
