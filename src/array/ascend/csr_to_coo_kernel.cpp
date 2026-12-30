// 每核处理一段CSR边，离散边编号逐目标写回。
#include "kernel_operator.h"
namespace {
// 缓存一段行指针，用边位置定位 CSR 行。
template <typename T>
class RowCursor {
 public:
  __aicore__ inline RowCursor(AscendC::GlobalTensor<T> ptr, uint64_t rows, AscendC::LocalTensor<T> tile)
      : ptr_(ptr), rows_(rows), tile_(tile) {}
  // 载入从指定行开始的行指针窗口。
  __aicore__ inline void Start(uint64_t row) {
    base_ = row_ = row;
    limit_ = rows_ - row < 256 ? rows_ : row + 256;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>((limit_ - row + 1) * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(tile_, ptr_[row], copy, AscendC::DataCopyPadExtParams<T>{});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    end = tile_.GetValue(1);
  }
  // 先查缓存窗口，跨窗口时二分定位边所在行。
  __aicore__ inline uint64_t Seek(uint64_t edge) {
    if (edge < end) return row_;
    if (row_ + 1 < limit_) {
      ++row_;
      end = tile_.GetValue(row_ + 1 - base_);
      if (edge < end) return row_;
      if (static_cast<uint64_t>(tile_.GetValue(limit_ - base_)) > edge) {
        uint32_t lo = row_ - base_, hi = limit_ - base_ - 1;
        while (lo < hi) {
          const uint32_t mid = (lo + hi) / 2;
          if (static_cast<uint64_t>(tile_.GetValue(mid + 1)) <= edge) lo = mid + 1;
          else hi = mid;
        }
        row_ = base_ + lo;
        end = tile_.GetValue(lo + 1);
        return row_;
      }
    }
    uint64_t lo = limit_, hi = rows_;
    while (lo < hi) {
      const uint64_t mid = lo + (hi - lo) / 2;
      if (static_cast<uint64_t>(ptr_.GetValue(mid + 1)) <= edge) lo = mid + 1;
      else hi = mid;
    }
    Start(lo);
    return lo;
  }
  uint64_t end = 0;
 private:
  AscendC::GlobalTensor<T> ptr_;
  uint64_t rows_;
  uint64_t base_ = 0;
  uint64_t limit_ = 0;
  uint64_t row_ = 0;
  AscendC::LocalTensor<T> tile_;
};
// 用向量重复指令把行号填满当前边区间。
template <typename T>
__aicore__ inline void FillRow(AscendC::LocalTensor<T> rows, uint32_t start, uint32_t count, uint32_t row) {
  constexpr uint32_t words = sizeof(T) / 4;
  constexpr uint32_t lanes = 64 / words;
  const uint64_t full = words == 1 ? ~uint64_t(0) : 0x5555555555555555ULL;
  auto out = rows.template ReinterpretCast<int32_t>();
  while (count) {
    const uint32_t lane = start % lanes;
    uint32_t repeats = 1, take = count < lanes - lane ? count : lanes - lane;
    uint64_t mask[1] = {full};
    if (!lane && count >= lanes) {
      repeats = count / lanes;
      take = repeats * lanes;
    } else {
      mask[0] &= (~uint64_t(0) >> (64 - take * words)) << (lane * words);
    }
    AscendC::Duplicate(out[(start - lane) * words], static_cast<int32_t>(row), mask, repeats, 1, 8);
    start += take;
    count -= take;
  }
}
// 先在 UB 整理对齐写回槽，再按任意 EID 逐目标写回。
template <typename T>
__aicore__ inline void Permute(
    AscendC::LocalTensor<T> rows, AscendC::LocalTensor<T> cols, AscendC::LocalTensor<T> ids, AscendC::GlobalTensor<T> out_row, AscendC::GlobalTensor<T> out_col,
    AscendC::LocalTensor<T> staged_row, AscendC::LocalTensor<T> staged_col, uint32_t n) {
  constexpr uint32_t align = 32 / sizeof(T);
  if constexpr (sizeof(T) == 4) {
    // 每个 ID 广播到一个 32 字节槽，尾块仅写出有效边。
    const uint8_t repeats = (n + 7) / 8;
    AscendC::Brcb(staged_row, rows, repeats, AscendC::BrcbRepeatParams{1, 8});
    AscendC::Brcb(staged_col, cols, repeats, AscendC::BrcbRepeatParams{1, 8});
  } else {
    for (uint32_t i = 0; i < n; ++i) {
      staged_row.SetValue(i * align, rows.GetValue(i));
      staged_col.SetValue(i * align, cols.GetValue(i));
    }
  }
  constexpr auto ready = sizeof(T) == 4 ? AscendC::HardEvent::V_MTE3 : AscendC::HardEvent::S_MTE3;
  AscendC::SetFlag<ready>(0);
  AscendC::WaitFlag<ready>(0);
  const AscendC::DataCopyExtParams one{1, sizeof(T), 0, 0, 0};
  // EID 可能离散，槽内数据已经就绪后逐目标搬出。
#pragma unroll 4
  for (uint32_t i = 0; i < n; ++i) {
    const T dst = ids.GetValue(i);
    AscendC::DataCopyPad(out_row[dst], staged_row[i * align], one);
    AscendC::DataCopyPad(out_col[dst], staged_col[i * align], one);
  }
}
// 按核分配边区间，展开 CSR 行号并按需重排。
template <typename T, bool Ordered>
__aicore__ inline void Convert(
    GM_ADDR ptr, GM_ADDR indices, GM_ADDR order, GM_ADDR row_out, GM_ADDR col_out,
    uint32_t num_rows, uint64_t nnz, uint32_t tile) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> pointer_buf, row_buf, col_buf, id_buf, dst_r, dst_c;
  AscendC::GlobalTensor<T> pointers, out_row, in_col, in_ids, out_col;
  pointers.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  out_row.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(row_out));
  pipe.InitBuffer(row_buf, tile * sizeof(T));
  pipe.InitBuffer(pointer_buf, 264 * sizeof(T));
  auto rows = row_buf.Get<T>();
  RowCursor<T> cursor(pointers, num_rows, pointer_buf.Get<T>());
  AscendC::LocalTensor<T> cols, ids, staged_row, staged_col;
  if constexpr (Ordered) {
    in_col.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(indices));
    in_ids.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(order));
    out_col.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(col_out));
    pipe.InitBuffer(col_buf, tile * sizeof(T));
    pipe.InitBuffer(id_buf, tile * sizeof(T));
    pipe.InitBuffer(dst_r, tile * 32);
    pipe.InitBuffer(dst_c, tile * 32);
    cols = col_buf.Get<T>();
    ids = id_buf.Get<T>();
    staged_row = dst_r.Get<T>();
    staged_col = dst_c.Get<T>();
  }
  const uint64_t chunk = ((nnz + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum() + 7) / 8 * 8;
  uint64_t begin = AscendC::GetBlockIdx() * chunk;
  uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  const bool by_row = !Ordered && num_rows >= AscendC::GetBlockNum() &&
                      nnz <= uint64_t(num_rows) * 128;
  // 非重排路径可按行切核，减少跨核重复查找行指针。
  if (by_row) {
    const uint64_t step = (uint64_t(num_rows) + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum();
    const uint64_t first = AscendC::GetBlockIdx() * step;
    if (first >= num_rows) return;
    begin = pointers.GetValue(first);
    end = pointers.GetValue(first + step < num_rows ? first + step : num_rows);
    if (begin < end) cursor.Start(first);
  } else if (begin < end && num_rows <= 256) {
    cursor.Start(0);
  }
  if (begin >= end) return;
  if constexpr (sizeof(T) == 8) {
    const uint32_t used = end - begin < tile ? end - begin : tile;
    AscendC::Duplicate(rows.template ReinterpretCast<int32_t>(), int32_t(0), used * 2);
    AscendC::PipeBarrier<PIPE_V>();
  }
  for (uint64_t base = begin; base < end; base += tile) {
    const uint32_t n = end - base < tile ? end - base : tile;
    const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    if constexpr (Ordered) {
      // 输入在上一轮散写发出后即可复用，输出槽等本轮行号生成后再复用。
      AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
      AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
      if constexpr (sizeof(T) == 4) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
      }
      const AscendC::DataCopyPadExtParams<T> pad{};
      AscendC::DataCopyPad(cols, in_col[base], copy, pad);
      AscendC::DataCopyPad(ids, in_ids[base], copy, pad);
    }
    for (uint32_t i = 0; i < n;) {
      const uint64_t row = cursor.Seek(base + i);
      const uint32_t stop = cursor.end - base < n ? cursor.end - base : n;
      FillRow(rows, i, stop - i, row);
      i = stop;
    }
    if constexpr (Ordered) {
      AscendC::PipeBarrier<PIPE_ALL>();
      Permute(rows, cols, ids, out_row, out_col, staged_row, staged_col, n);
    } else {
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
      AscendC::DataCopyPad(out_row[base], rows, copy);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
  }
}
}
#define CSR_TO_COO_ENTRY(NAME, TYPE, ORDERED)                                   \
extern "C" __global__ __aicore__ void NAME(GM_ADDR ptr, GM_ADDR idx, GM_ADDR ids, \
    GM_ADDR rows, GM_ADDR cols, uint32_t num_rows, uint64_t nnz, uint32_t tile) { \
  Convert<TYPE, ORDERED>(ptr, idx, ids, rows, cols, num_rows, nnz, tile);        \
}
CSR_TO_COO_ENTRY(csr_to_coo_int32, int32_t, false)
CSR_TO_COO_ENTRY(csr_to_coo_int64, int64_t, false)
CSR_TO_COO_ENTRY(csr_to_coo_order_int32, int32_t, true)
CSR_TO_COO_ENTRY(csr_to_coo_order_int64, int64_t, true)
#undef CSR_TO_COO_ENTRY
