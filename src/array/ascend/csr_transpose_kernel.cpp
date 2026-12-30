// 设备端先统计转置行长度，再计算行指针并写出转置边。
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
constexpr uint32_t kTile = 1024;
constexpr uint32_t kBatch = 64;
// 把每核处理的边数对齐到搬运粒度。
__aicore__ inline uint64_t EdgeChunk(uint64_t nnz) {
  return ((nnz + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum() + 7) / 8 * 8;
}
// 按目标列统计转置后的每行长度。
template <typename IdT, typename CountT>
__aicore__ inline void Count(GM_ADDR indices, GM_ADDR counts, uint64_t nnz, uint64_t first, uint32_t cols) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> hist_buf, in_buf;
  const uint32_t stride = (cols + 7) / 8 * 8;
  // 相邻边分到两个直方图，减少相同列的读改写依赖，最后向量归并。
  constexpr uint32_t banks = sizeof(CountT) == 4 ? 2 : 1;
  pipe.InitBuffer(hist_buf, banks * stride * sizeof(CountT));
  auto hist = hist_buf.Get<CountT>();
  pipe.InitBuffer(in_buf, kTile * sizeof(IdT));
  auto input = in_buf.Get<IdT>();
  AscendC::GlobalTensor<IdT> idx;
  idx.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(indices));
  AscendC::GlobalTensor<CountT> out;
  out.SetGlobalBuffer(reinterpret_cast<__gm__ CountT*>(counts));
  AscendC::Duplicate<int32_t>(hist.template ReinterpretCast<int32_t>(), 0, banks * stride * sizeof(CountT) / 4);
  AscendC::PipeBarrier<PIPE_ALL>();
  const uint64_t chunk = EdgeChunk(nnz);
  const uint64_t begin = chunk * AscendC::GetBlockIdx();
  const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(IdT)), 0, 0, 0};
    AscendC::DataCopyPad(input, idx[base], copy, AscendC::DataCopyPadExtParams<IdT>{});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    uint32_t i = 0;
    if constexpr (banks == 2) {
      for (; i + 1 < n; i += 2) {
        const uint64_t a = input.GetValue(i) - first;
        const uint64_t b = input.GetValue(i + 1) - first;
        const CountT x = hist.GetValue(a < cols ? a : 0);
        const CountT y = hist.GetValue(stride + (b < cols ? b : 0));
        if (a < cols) hist.SetValue(a, x + 1);
        if (b < cols) hist.SetValue(stride + b, y + 1);
      }
    }
    for (; i < n; ++i) {
      const uint64_t c = input.GetValue(i) - first;
      if (c < cols) hist.SetValue(c, hist.GetValue(c) + 1);
    }
  }
  if constexpr (banks == 2) {
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    AscendC::Add(hist, hist, hist[stride], stride);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
  } else {
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
  }
  AscendC::DataCopy(out[AscendC::GetBlockIdx() * stride], hist, stride);
  AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}
constexpr uint32_t kPrefixColumns = 512;
// 合并不同核对同一目标列的局部计数。
template <typename CountT>
__aicore__ inline void AddCounts(AscendC::LocalTensor<CountT> sum, AscendC::LocalTensor<CountT> input, uint32_t count) {
  if constexpr (sizeof(CountT) == 4) {
    AscendC::Add(sum, sum, input, count);
  } else {
    for (uint32_t i = 0; i < count; ++i)
      sum.SetValue(i, sum.GetValue(i) + input.GetValue(i));
  }
}
// 归并计数并计算本列的写出基址。
template <typename CountT>
__aicore__ inline void ReduceColumns(GM_ADDR counts, GM_ADDR carry, uint32_t blocks, uint64_t first, uint32_t cols) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sums_buf, input_buf, tile_buf;
  pipe.InitBuffer(sums_buf, kPrefixColumns * sizeof(CountT));
  auto sums = sums_buf.Get<CountT>();
  pipe.InitBuffer(input_buf, kPrefixColumns * sizeof(CountT));
  auto input = input_buf.Get<CountT>();
  pipe.InitBuffer(tile_buf, 8 * sizeof(CountT));
  auto tile = tile_buf.Get<CountT>();
  AscendC::GlobalTensor<CountT> matrix;
  matrix.SetGlobalBuffer(reinterpret_cast<__gm__ CountT*>(counts));
  AscendC::GlobalTensor<CountT> state;
  state.SetGlobalBuffer(reinterpret_cast<__gm__ CountT*>(carry));
  const uint32_t start = AscendC::GetBlockIdx() * kPrefixColumns;
  const uint32_t n = cols - start < kPrefixColumns ? cols - start : kPrefixColumns;
  const uint32_t stride = (cols + 7) / 8 * 8;
  const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(CountT)), 0, 0, 0};
  const AscendC::DataCopyPadExtParams<CountT> pad{};
  AscendC::DataCopyPad(sums, matrix[start], copy, pad);
  AscendC::PipeBarrier<PIPE_ALL>();
  for (uint32_t b = 1; b < blocks; ++b) {
    AscendC::DataCopyPad(input, matrix[b * stride + start], copy, pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    AddCounts(sums, input, n);
    AscendC::PipeBarrier<PIPE_ALL>();
  }
  CountT initial = 0;
  if (!start && first) {
    AscendC::DataCopyPad(tile, state, AscendC::DataCopyExtParams{1, sizeof(CountT), 0, 0, 0}, pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    initial = tile.GetValue(0);
  }
  CountT total = initial;
  for (uint32_t i = 0; i < n; ++i) total += sums.GetValue(i);
  tile.SetValue(0, total);
  tile.SetValue(1, initial);
  AscendC::PipeBarrier<PIPE_ALL>();
  AscendC::DataCopyPad(matrix[blocks * stride + start], sums, copy);
  AscendC::DataCopyPad(state[(AscendC::GetBlockIdx() + 1) * 8], tile, AscendC::DataCopyExtParams{1, 2 * sizeof(CountT), 0, 0, 0});
  AscendC::PipeBarrier<PIPE_ALL>();
}
// 对列计数求前缀和，生成转置 CSR 行指针。
template <typename IdT, typename CountT>
__aicore__ inline void Prefix(GM_ADDR counts, GM_ADDR offsets, GM_ADDR outptr, GM_ADDR carry, uint32_t blocks, uint64_t first, uint32_t cols) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sum_buf, tmp_buf, ptr_buf, tile_buf;
  const bool tiled = AscendC::GetBlockNum() > 1;
  const uint32_t block = AscendC::GetBlockIdx(), start = block * kPrefixColumns;
  const uint32_t n = tiled && cols - start > kPrefixColumns ? kPrefixColumns : cols - start;
  const uint32_t stride = (cols + 7) / 8 * 8;
  const uint32_t local_stride = (n + 7) / 8 * 8;
  pipe.InitBuffer(sum_buf, local_stride * sizeof(CountT));
  auto sums = sum_buf.Get<CountT>();
  pipe.InitBuffer(tmp_buf, local_stride * sizeof(CountT));
  auto tmp = tmp_buf.Get<CountT>();
  pipe.InitBuffer(ptr_buf, (kTile + 8) * sizeof(IdT));
  auto ptr = ptr_buf.Get<IdT>();
  pipe.InitBuffer(tile_buf, AscendC::GetBlockNum() * 8 * sizeof(CountT));
  auto tiles = tile_buf.Get<CountT>();
  AscendC::GlobalTensor<CountT> matrix;
  matrix.SetGlobalBuffer(reinterpret_cast<__gm__ CountT*>(counts));
  AscendC::GlobalTensor<CountT> starts;
  starts.SetGlobalBuffer(reinterpret_cast<__gm__ CountT*>(offsets));
  AscendC::GlobalTensor<CountT> state;
  state.SetGlobalBuffer(reinterpret_cast<__gm__ CountT*>(carry));
  AscendC::GlobalTensor<IdT> out;
  out.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outptr));
  const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(CountT)), 0, 0, 0};
  const AscendC::DataCopyExtParams one{1, sizeof(CountT), 0, 0, 0};
  const AscendC::DataCopyPadExtParams<CountT> pad{};
  CountT position = 0;
  if (tiled) {
    AscendC::DataCopy(tiles, state[8], (block + 1) * 8);
    AscendC::DataCopyPad(sums, matrix[blocks * stride + start], copy, pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    position = block ? 0 : tiles.GetValue(1);
    for (uint32_t b = 0; b < block; ++b) position += tiles.GetValue(b * 8);
  } else {
    AscendC::DataCopyPad(sums, matrix, copy, pad);
    if (first) AscendC::DataCopyPad(tiles, state, one, pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    if (first) position = tiles.GetValue(0);
    for (uint32_t b = 1; b < blocks; ++b) {
      AscendC::DataCopyPad(tmp, matrix[b * stride], copy, pad);
      AscendC::PipeBarrier<PIPE_ALL>();
      AddCounts(sums, tmp, n);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }
  uint32_t staged = 0;
  uint64_t out_base = first + start;
  for (uint32_t i = 0; i < n; ++i) {
    const CountT count = sums.GetValue(i);
    sums.SetValue(i, position);
    ptr.SetValue(staged++, position);
    position += count;
    if (staged == kTile) {
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopyPad(out[out_base], ptr, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(staged * sizeof(IdT)), 0, 0, 0});
      AscendC::PipeBarrier<PIPE_ALL>();
      out_base += staged;
      staged = 0;
    }
  }
  const bool last = block + 1 == AscendC::GetBlockNum();
  if (last) { ptr.SetValue(staged++, position); tiles.SetValue(0, position); }
  AscendC::PipeBarrier<PIPE_ALL>();
  if (staged) AscendC::DataCopyPad(out[out_base], ptr, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(staged * sizeof(IdT)), 0, 0, 0});
  if (last) AscendC::DataCopyPad(state, tiles, one);
  for (uint32_t b = 0; b < blocks; ++b) {
    AscendC::DataCopyPad(starts[b * stride + start], sums, copy);
    if (b + 1 == blocks) break;
    AscendC::DataCopyPad(tmp, matrix[b * stride + start], copy, pad);
    AscendC::PipeBarrier<PIPE_ALL>();
    AddCounts(sums, tmp, n);
    AscendC::PipeBarrier<PIPE_ALL>();
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
// 根据列的写出偏移写入转置边。
template <typename IdT, typename CountT>
__aicore__ inline void WriteEdges(AscendC::LocalTensor<CountT> dest, AscendC::LocalTensor<IdT> rows, AscendC::LocalTensor<IdT> ids,
                                  AscendC::GlobalTensor<IdT> outidx, AscendC::GlobalTensor<IdT> outdata, uint32_t n) {
  const AscendC::DataCopyExtParams one{1, sizeof(IdT), 0, 0, 0};
  constexpr uint32_t align = 32 / sizeof(IdT);
  // 上一批写回期间，标量流水线已在另一槽整理当前批。
  AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
  AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
#pragma unroll 4
  for (uint32_t i = 0; i < n; ++i) {
    const auto target = dest.GetValue(i);
    AscendC::DataCopyPad(outidx[target], rows[i * align], one);
    AscendC::DataCopyPad(outdata[target], ids[i * align], one);
  }
}
// 搬入输入边并分批写到转置后的行。
template <typename IdT, typename CountT>
__aicore__ inline void Scatter(
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR offsets, GM_ADDR outidx, GM_ADDR outdata,
    uint64_t rows, uint64_t nnz, uint64_t first, uint32_t cols, bool has_data) {
  AscendC::TPipe pipe;
  constexpr uint32_t align = 32 / sizeof(IdT);
  const uint32_t stride = (cols + 7) / 8 * 8;
  const uint64_t chunk = EdgeChunk(nnz), begin = AscendC::GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < nnz ? begin + chunk : nnz;
  if (begin >= end) return;
  AscendC::TBuf<AscendC::TPosition::VECCALC> pos_buf, ptr_buf, col_buf, eid_buf, dst_buf, row_buf, value_buf;
  AscendC::GlobalTensor<IdT> pointers, in_idx, in_data, out_idx, out_data;
  AscendC::GlobalTensor<CountT> starts;
  pointers.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(ptr));
  in_idx.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(idx));
  in_data.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(data));
  out_idx.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outidx));
  out_data.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outdata));
  starts.SetGlobalBuffer(reinterpret_cast<__gm__ CountT*>(offsets));
  pipe.InitBuffer(pos_buf, stride * sizeof(CountT));
  auto pos = pos_buf.Get<CountT>();
  pipe.InitBuffer(ptr_buf, 264 * sizeof(IdT));
  RowCursor<IdT> cursor(pointers, rows, ptr_buf.Get<IdT>());
  pipe.InitBuffer(col_buf, kTile * sizeof(IdT));
  auto columns = col_buf.Get<IdT>();
  pipe.InitBuffer(eid_buf, kTile * sizeof(IdT));
  auto eids = eid_buf.Get<IdT>();
  pipe.InitBuffer(dst_buf, kBatch * sizeof(CountT));
  auto dest = dst_buf.Get<CountT>();
  pipe.InitBuffer(row_buf, 2 * kBatch * 32);
  auto out_rows = row_buf.Get<IdT>();
  pipe.InitBuffer(value_buf, 2 * kBatch * 32);
  auto out_ids = value_buf.Get<IdT>();
  AscendC::DataCopy(pos, starts[AscendC::GetBlockIdx() * stride], stride);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
  if (!begin || rows <= 256) cursor.Start(0);
  uint32_t pending = 0, slot = 0;
  const auto writeDone = pipe.AllocEventID<AscendC::HardEvent::MTE3_S>();
  AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(writeDone);
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(IdT)), 0, 0, 0};
    const AscendC::DataCopyPadExtParams<IdT> pad{};
    AscendC::DataCopyPad(columns, in_idx[base], copy, pad);
    if (has_data) AscendC::DataCopyPad(eids, in_data[base], copy, pad);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    // 同一行的连续边复用行号，只在跨行时推进指针窗口。
    for (uint32_t i = 0; i < n;) {
      const IdT row = cursor.Seek(base + i);
      const uint32_t stop = cursor.end - base < n ? cursor.end - base : n;
      for (; i < stop; ++i) {
        const uint64_t col = columns.GetValue(i) - first;
        if (col >= cols) continue;
        const CountT target = pos.GetValue(col);
        pos.SetValue(col, target + 1);
        dest.SetValue(pending, target);
        out_rows.SetValue(slot + pending * align, row);
        out_ids.SetValue(slot + pending * align, has_data ? eids.GetValue(i) : static_cast<IdT>(base + i));
        if (++pending == kBatch) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(writeDone);
          WriteEdges(dest, out_rows[slot], out_ids[slot], out_idx, out_data, pending);
          AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(writeDone);
          slot ^= kBatch * align;
          pending = 0;
        }
      }
    }
  }
  AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(writeDone);
  pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(writeDone);
  if (pending) WriteEdges(dest, out_rows[slot], out_ids[slot], out_idx, out_data, pending);
}
// 空图时把输出行指针清零。
template <typename IdT>
__aicore__ inline void Zero(GM_ADDR outptr, uint64_t size) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, kTile * sizeof(IdT));
  auto staging = buf.Get<IdT>();
  AscendC::Duplicate<int32_t>(staging.template ReinterpretCast<int32_t>(), 0, kTile * sizeof(IdT) / 4);
  AscendC::PipeBarrier<PIPE_ALL>();
  AscendC::GlobalTensor<IdT> out;
  out.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(outptr));
  const uint64_t chunk = ((size + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum() + 7) / 8 * 8;
  const uint64_t begin = AscendC::GetBlockIdx() * chunk;
  const uint64_t end = begin + chunk < size ? begin + chunk : size;
  for (uint64_t base = begin; base < end; base += kTile) {
    const uint32_t n = end - base < kTile ? end - base : kTile;
    AscendC::DataCopyPad(out[base], staging, AscendC::DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(IdT)), 0, 0, 0});
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
}
#define TRANSPOSE_KERNELS(SUFFIX, ID_T, COUNT_T)                               \
extern "C" __global__ __aicore__ void csr_transpose_count_##SUFFIX(            \
    GM_ADDR idx, GM_ADDR counts, uint64_t nnz, uint64_t first, uint32_t cols) { \
  Count<ID_T, COUNT_T>(idx, counts, nnz, first, cols);                         \
}                                                                              \
extern "C" __global__ __aicore__ void csr_transpose_prefix_##SUFFIX(           \
    GM_ADDR counts, GM_ADDR offsets, GM_ADDR outptr, GM_ADDR carry,            \
    uint32_t blocks, uint64_t first, uint32_t cols) {                          \
  Prefix<ID_T, COUNT_T>(counts, offsets, outptr, carry, blocks, first, cols);  \
}                                                                              \
extern "C" __global__ __aicore__ void csr_transpose_reduce_##SUFFIX( \
    GM_ADDR counts, GM_ADDR carry, uint32_t blocks, uint64_t first, uint32_t cols) { \
  ReduceColumns<COUNT_T>(counts, carry, blocks, first, cols); \
} \
extern "C" __global__ __aicore__ void csr_transpose_scatter_##SUFFIX(          \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR offsets, GM_ADDR outidx,   \
    GM_ADDR outdata, uint64_t rows, uint64_t nnz, uint64_t first,              \
    uint32_t cols, uint32_t has_data) {                                        \
  Scatter<ID_T, COUNT_T>(ptr, idx, data, offsets, outidx, outdata, rows, nnz,  \
                         first, cols, has_data);                              \
}                                                                              \
extern "C" __global__ __aicore__ void csr_transpose_zero_##SUFFIX(             \
    GM_ADDR outptr, uint64_t size) { Zero<ID_T>(outptr, size); }
TRANSPOSE_KERNELS(int32, int32_t, int32_t)
TRANSPOSE_KERNELS(int64, int64_t, int32_t)
TRANSPOSE_KERNELS(int64_wide, int64_t, int64_t)
#undef TRANSPOSE_KERNELS
