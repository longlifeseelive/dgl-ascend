#include "kernel_operator.h"
using namespace AscendC;

template <typename T>
__aicore__ void Count(GM_ADDR ptr, GM_ADDR idx, GM_ADDR rows, GM_ADDR cols,
                      GM_ADDR stats, uint64_t m, uint64_t n, uint64_t queries,
                      uint32_t rs, uint32_t cs) {
  GlobalTensor<T> p, j, r, c;
  GlobalTensor<uint64_t> out;
  p.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  j.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(idx));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rows));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cols));
  out.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats));
  uint64_t total = 0, error = 0;
  const uint64_t chunk = ((queries + GetBlockNum() - 1) / GetBlockNum() + 7) / 8 * 8;
  const uint64_t begin = GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < queries ? begin + chunk : queries;
  for (uint64_t q = begin; q < end; ++q) {
    const T row = r.GetValue(rs ? q : 0), col = c.GetValue(cs ? q : 0);
    const bool good_row = row >= 0 && static_cast<uint64_t>(row) < m;
    const bool good_col = col >= 0 && static_cast<uint64_t>(col) < n;
    if (!good_row || !good_col) {
      if (!error) error = 2 * q + (good_row ? 2 : 1);
      continue;
    }
    for (uint64_t edge = p.GetValue(row); edge < static_cast<uint64_t>(p.GetValue(row + 1)); ++edge)
      total += j.GetValue(edge) == col;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 32);
  auto state = buf.Get<uint64_t>();
  state.SetValue(0, total);
  state.SetValue(1, error);
  state.SetValue(2, 0);
  state.SetValue(3, 0);
  SetFlag<HardEvent::S_MTE3>(0);
  WaitFlag<HardEvent::S_MTE3>(0);
  DataCopyPad(out[GetBlockIdx() * 4], state, DataCopyExtParams{1, 32, 0, 0, 0});
}

extern "C" __global__ __aicore__ void csr_all_prefix(
    GM_ADDR stats, GM_ADDR summary, uint32_t cores) {
  if (GetBlockIdx()) return;
  GlobalTensor<uint64_t> input, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(stats));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(summary));
  uint64_t total = 0, error = 0;
  for (uint32_t b = 0; b < cores; ++b) {
    const uint64_t code = input.GetValue(b * 4 + 1);
    if (code && (!error || code < error)) error = code;
    total += input.GetValue(b * 4);
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 32);
  auto local = buf.Get<uint64_t>();
  local.SetValue(0, total);
  local.SetValue(1, error);
  local.SetValue(2, 0);
  local.SetValue(3, 0);
  SetFlag<HardEvent::S_MTE3>(0);
  WaitFlag<HardEvent::S_MTE3>(0);
  DataCopyPad(output, local, DataCopyExtParams{1, 32, 0, 0, 0});
}

template <typename T>
__aicore__ void Emit(GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows,
                     GM_ADDR cols, GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_ids,
                     uint64_t queries, uint32_t rs, uint32_t cs, uint32_t has_data) {
  if (GetBlockIdx()) return;
  GlobalTensor<T> p, j, ids, r, c, out_r, out_c, out_i;
  p.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  j.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(idx));
  ids.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(data));
  r.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rows));
  c.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cols));
  out_r.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out_rows));
  out_c.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out_cols));
  out_i.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out_ids));
  TPipe pipe;
  TBuf<TPosition::VECCALC> rb, cb, ib;
  pipe.InitBuffer(rb, 256 * sizeof(T));
  pipe.InitBuffer(cb, 256 * sizeof(T));
  pipe.InitBuffer(ib, 256 * sizeof(T));
  auto rr = rb.Get<T>(), cc = cb.Get<T>(), ii = ib.Get<T>();
  uint64_t cursor = 0;
  uint32_t pending = 0;
  for (uint64_t q = 0; q < queries; ++q) {
    const T row = r.GetValue(rs ? q : 0), col = c.GetValue(cs ? q : 0);
    for (uint64_t edge = p.GetValue(row); edge < static_cast<uint64_t>(p.GetValue(row + 1)); ++edge) {
      if (j.GetValue(edge) != col) continue;
      rr.SetValue(pending, row);
      cc.SetValue(pending, col);
      ii.SetValue(pending++, has_data ? ids.GetValue(edge) : static_cast<T>(edge));
      if (pending != 256) continue;
      SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
      DataCopyPad(out_r[cursor], rr, DataCopyExtParams{1, 256 * sizeof(T), 0, 0, 0});
      DataCopyPad(out_c[cursor], cc, DataCopyExtParams{1, 256 * sizeof(T), 0, 0, 0});
      DataCopyPad(out_i[cursor], ii, DataCopyExtParams{1, 256 * sizeof(T), 0, 0, 0});
      SetFlag<HardEvent::MTE3_S>(0); WaitFlag<HardEvent::MTE3_S>(0);
      cursor += 256;
      pending = 0;
    }
  }
  if (pending) {
    SetFlag<HardEvent::S_MTE3>(0); WaitFlag<HardEvent::S_MTE3>(0);
    const DataCopyExtParams copy{1, pending * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(out_r[cursor], rr, copy);
    DataCopyPad(out_c[cursor], cc, copy);
    DataCopyPad(out_i[cursor], ii, copy);
  }
}

#define ALL_ENTRY(SUFFIX, T) \
extern "C" __global__ __aicore__ void csr_all_count_##SUFFIX( \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR rows, GM_ADDR cols, GM_ADDR records, GM_ADDR stats, \
    uint64_t m, uint64_t n, uint64_t queries, uint32_t rs, uint32_t cs, uint32_t sorted) { \
  Count<T>(ptr, idx, rows, cols, stats, m, n, queries, rs, cs); \
} \
extern "C" __global__ __aicore__ void csr_all_emit_##SUFFIX( \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows, GM_ADDR cols, \
    GM_ADDR out_rows, GM_ADDR out_cols, GM_ADDR out_ids, uint64_t queries, \
    uint32_t rs, uint32_t cs, uint32_t has_data, uint32_t sorted) { \
  Emit<T>(ptr, idx, data, rows, cols, out_rows, out_cols, out_ids, queries, rs, cs, has_data); \
}
ALL_ENTRY(int32, int32_t)
ALL_ENTRY(int64, int64_t)
#undef ALL_ENTRY
