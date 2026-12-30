// 设备端按查询行搜索列号，未命中按调用约定填充。
#include "kernel_operator.h"
namespace {
constexpr uint32_t kRowHead = 128;
// 先检查查询范围，再加载目标行的首段列号。
template <typename T>
struct QueryRows {
  AscendC::GlobalTensor<T> indptr, indices;
  AscendC::LocalTensor<T> pointers;
  uint64_t num_rows, num_cols;
  bool cached;
  // 越界查询按空行处理；有效查询搬入首段列号。
  __aicore__ inline void LoadHead(T row, T col, AscendC::LocalTensor<T> head, AscendC::LocalTensor<T> starts, AscendC::LocalTensor<T> stops, uint32_t slot) {
    const bool valid_row = static_cast<uint64_t>(row) < num_rows;
    const bool valid_col = static_cast<uint64_t>(col) < num_cols;
    T start = 0, stop = 0;
    if (valid_row && valid_col) {
      start = cached ? pointers.GetValue(row) : indptr.GetValue(row);
      stop = cached ? pointers.GetValue(row + 1) : indptr.GetValue(row + 1);
    }
    starts.SetValue(slot, start);
    stops.SetValue(slot, stop);
    const uint64_t degree = stop - start;
    if (degree) {
      const uint32_t take = degree < kRowHead ? degree : kRowHead;
      const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(take * sizeof(T)), 0, 0, 0};
      AscendC::DataCopyPad(head, indices[start], copy, AscendC::DataCopyPadExtParams<T>{});
    }
  }
};
// 将 int32 或 int64 比较结果还原为有效位置掩码。
template <typename T>
__aicore__ inline uint64_t MaskWord(AscendC::LocalTensor<uint64_t> low, AscendC::LocalTensor<uint64_t> high, uint32_t slot, uint32_t count, uint32_t group) {
  constexpr uint32_t words = sizeof(T) / 4, span = 64 / words;
  if (group * span >= count) return 0;
  uint64_t bits = low.GetValue(slot);
  if constexpr (words == 2) bits &= (high.GetValue(slot) >> 1) & 0x5555555555555555ULL;
  const uint32_t valid = count - group * span;
  if (valid < span) bits &= (uint64_t(1) << (valid * words)) - 1;
  return bits;
}
// 对批量查询行的首段列号做向量比较。
template <typename T, uint32_t Batch>
class HeadMatches {
  static constexpr uint32_t words = sizeof(T) / 4;
  static constexpr uint32_t groups = kRowHead * words / 64;
  AscendC::TBuf<AscendC::TPosition::VECCALC> seeds_, masks_;
 public:
  // 申请批量比较所需的掩码缓冲区。
  __aicore__ inline void Init(AscendC::TPipe* pipe) {
    pipe->InitBuffer(seeds_, Batch * 32 * words);
    pipe->InitBuffer(masks_, groups * Batch * 8 * words);
  }
  // 将每个查询列广播到行段并生成命中掩码。
  __aicore__ inline void CompareRows(AscendC::LocalTensor<T> rows, AscendC::LocalTensor<T> cols, uint32_t count, bool per_query) {
    auto seeds = seeds_.Get<int32_t>();
    if (per_query) {
      AscendC::Brcb(seeds, cols.template ReinterpretCast<int32_t>(), (count * words + 7) / 8, AscendC::BrcbRepeatParams{1, 8});
    } else {
      const T col = cols.GetValue(0);
      AscendC::Duplicate(seeds, static_cast<int32_t>(col), words == 1 ? Batch * 8 : 8);
      if constexpr (words == 2)
        AscendC::Duplicate(seeds[8], static_cast<int32_t>(static_cast<uint64_t>(col) >> 32), 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BinaryRepeatParams repeat;
    repeat.src1BlkStride = 0;
    repeat.src0RepStride = kRowHead * words / 8;
    repeat.src1RepStride = words == 1 || per_query ? words : 0;
    auto data = rows.template ReinterpretCast<int32_t>();
    auto mask = masks_.Get<uint8_t>();
    for (uint32_t g = 0; g < groups; ++g) {
      AscendC::Compare(mask[g * Batch * 8], data[g * 64], seeds, AscendC::CMPMODE::EQ, uint64_t(64), static_cast<uint8_t>(count), repeat);
      if constexpr (words == 2)
        AscendC::Compare(mask[(groups + g) * Batch * 8], data[g * 64], seeds[8], AscendC::CMPMODE::EQ, uint64_t(64), static_cast<uint8_t>(count), repeat);
    }
  }
  // 读取一个查询在指定向量组中的有效命中位。
  __aicore__ inline uint64_t Get(uint32_t query, uint32_t g, uint32_t count) {
    auto mask = masks_.Get<uint64_t>();
    return MaskWord<T>(mask, mask[(words - 1) * groups * Batch], g * Batch + query, count, g);
  }
  // 找出首段中第一个命中位置。
  __aicore__ inline int32_t First(uint32_t query, uint32_t count) {
    auto mask = masks_.Get<uint64_t>();
    if constexpr (words == 1) {
      uint64_t bits = mask.GetValue(query);
      uint32_t begin = 0;
      if (!bits && count > 64) {
        begin = 64;
        bits = mask.GetValue(Batch + query);
      }
      if (bits) {
        const uint32_t pos = begin + AscendC::GetSFFValue<1>(bits);
        if (pos < count) return pos;
      }
    } else {
      for (uint32_t g = 0; g * 32 < count; ++g) {
        const uint64_t bits = Get(query, g, count);
        if (bits) return g * 32 + AscendC::GetSFFValue<1>(bits) / words;
      }
    }
    return -1;
  }
};
// 分段扫描长行的剩余列号。
template <typename IdT>
class TailMatches {
 public:
  static constexpr uint32_t kWords = sizeof(IdT) / 4;
  static constexpr uint32_t kSpan = 64 / kWords;
  static constexpr uint32_t kScan = 4096 / kWords;
  // 申请长行分段扫描的比较缓冲区。
  __aicore__ inline void Init(AscendC::TPipe* pipe) {
    pipe->InitBuffer(low_, kScan * kWords / 8);
    pipe->InitBuffer(high_, sizeof(IdT) == 8 ? kScan * kWords / 8 : 32);
  }
  // 搬入长行的一段列号并生成相等掩码。
  __aicore__ inline void Scan(AscendC::LocalTensor<IdT> input, AscendC::GlobalTensor<IdT> idx, uint64_t pos, IdT col, uint32_t take) {
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(take * sizeof(IdT)), 0, 0, 0};
    AscendC::DataCopyPad(input, idx[pos], copy, AscendC::DataCopyPadExtParams<IdT>{});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    const uint32_t lanes = (take * kWords + 63) / 64 * 64;
    auto words = input.template ReinterpretCast<int32_t>();
    AscendC::CompareScalar(low_.Get<uint8_t>(), words, static_cast<int32_t>(col), AscendC::CMPMODE::EQ, lanes);
    if constexpr (sizeof(IdT) == 8)
      AscendC::CompareScalar(high_.Get<uint8_t>(), words, static_cast<int32_t>(static_cast<uint64_t>(col) >> 32), AscendC::CMPMODE::EQ, lanes);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
  }
  // 读取长行当前段的有效命中位。
  __aicore__ inline uint64_t Get(uint32_t word, uint32_t take) {
    return MaskWord<IdT>(low_.Get<uint64_t>(), high_.Get<uint64_t>(), word, take, word);
  }
 private:
  AscendC::TBuf<AscendC::TPosition::VECCALC> low_, high_;
};
constexpr uint32_t kPtrLimit = 12288;
template <typename IdT, typename OutT, bool Weighted>
class KernelLookup {
 public:
  static constexpr uint32_t kBatch = sizeof(IdT) == 4 ? 128 : 64;
  // 尽量整批搬入每核查询并集中写回，int64 行指针缓存需预留 96 KiB。
  static constexpr uint32_t kQueries = sizeof(IdT) == 4 ? 2048 : 512;
  static constexpr uint32_t kRow = kRowHead;
  // 绑定查询与 CSR 地址，按核划分工作并申请 UB 缓冲区。
  __aicore__ inline void Init(
      GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows, GM_ADDR cols, GM_ADDR weights, GM_ADDR out, uint32_t num_rows,
      uint64_t num_cols, uint64_t count, uint32_t row_stride, uint32_t col_stride, uint32_t has_data, uint64_t filler, AscendC::TPipe* pipe) {
    ptr_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(ptr));
    idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(idx));
    data_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(data));
    rows_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(rows));
    cols_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ IdT*>(cols));
    weights_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(weights));
    out_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(out));
    num_rows_ = num_rows; num_cols_ = num_cols;
    row_stride_ = row_stride; col_stride_ = col_stride;
    has_data_ = has_data; filler_ = static_cast<OutT>(filler);
    const uint64_t chunk = ((count + AscendC::GetBlockNum() - 1) / AscendC::GetBlockNum() + 7) / 8 * 8;
    begin_ = AscendC::GetBlockIdx() * chunk;
    end_ = begin_ + chunk < count ? begin_ + chunk : count;
    cache_ptr_ = num_rows < kPtrLimit && chunk >= kBatch;
    pipe->InitBuffer(ptr_buf_, cache_ptr_ ? ((num_rows + 8) / 8 * 8) * sizeof(IdT) : 32);
    pipe->InitBuffer(rows_buf_, kQueries * sizeof(IdT));
    pipe->InitBuffer(cols_buf_, kQueries * sizeof(IdT));
    pipe->InitBuffer(out_buf_, kQueries * sizeof(OutT));
    pipe->InitBuffer(row_buf_, kBatch * kRow * sizeof(IdT));
    pipe->InitBuffer(start_buf_, kBatch * sizeof(IdT));
    pipe->InitBuffer(end_buf_, kBatch * sizeof(IdT));
    heads_.Init(pipe);
    tail_.Init(pipe);
    pipe->InitBuffer(eid_buf_, kBatch * 32);
    pipe->InitBuffer(value_buf_, Weighted ? kBatch * 32 : 32);
    pipe->InitBuffer(field_offsets_buf_, kBatch * sizeof(OutT));
  }
  // 选择查询布局后执行批量查询。
  __aicore__ inline void Process() {
    const bool contiguous = cache_ptr_ && row_stride_ && col_stride_;
    if (has_data_) {
      if (contiguous) ProcessQueries<true, true>();
      else ProcessQueries<false, true>();
    } else {
      if (contiguous) ProcessQueries<true, false>();
      else ProcessQueries<false, false>();
    }
  }
 private:
  // 批量搬入行列查询，首段向量比较后补查长行。
  template <bool Contiguous, bool ExplicitIds>
  __aicore__ inline void ProcessQueries() {
    if (begin_ >= end_) return;
    auto pointers = ptr_buf_.Get<IdT>();
    auto rows = rows_buf_.Get<IdT>();
    auto cols = cols_buf_.Get<IdT>();
    auto result = out_buf_.Get<OutT>();
    auto row_data = row_buf_.Get<IdT>();
    auto starts = start_buf_.Get<IdT>();
    auto ends = end_buf_.Get<IdT>();
    auto eid_slots = eid_buf_.Get<IdT>();
    auto value_slots = value_buf_.Get<OutT>();
    auto offsets = field_offsets_buf_.Get<uint32_t>();
    constexpr uint32_t out_words = sizeof(OutT) / 4;
    const AscendC::DataCopyExtParams valueCopy{1, sizeof(OutT), 0, 0, 0};
    const AscendC::DataCopyPadExtParams<OutT> valuePad{};
    // 建立 AscendC::Gather 偏移表时预取行指针，首批查询搬入后统一等待。
    const AscendC::DataCopyPadExtParams<IdT> pad{};
    if (cache_ptr_) {
      const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>((num_rows_ + 1) * sizeof(IdT)), 0, 0, 0};
      AscendC::DataCopyPad(pointers, ptr_gm_, copy, pad);
    }
    const uint32_t slots = end_ - begin_ < kBatch ? end_ - begin_ : kBatch;
    if constexpr (out_words == 1) {
      auto index = offsets.template ReinterpretCast<int32_t>();
      AscendC::CreateVecIndex(index, int32_t(0), slots);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Muls(index, index, int32_t(32), slots);
      AscendC::PipeBarrier<PIPE_V>();
    } else for (uint32_t i = 0; i < slots; ++i) {
      offsets.SetValue(i * out_words, i * 32);
      offsets.SetValue(i * out_words + 1, i * 32 + 4);
    }
    const bool row_vector = Contiguous || row_stride_;
    const bool col_vector = Contiguous || col_stride_;
    const bool local_pointers = Contiguous || cache_ptr_;
    QueryRows<IdT> matrix{ptr_gm_, idx_gm_, pointers, num_rows_, num_cols_,
                                     local_pointers};
    for (uint64_t base = begin_; base < end_; base += kQueries) {
      const uint32_t n = end_ - base < kQueries ? end_ - base : kQueries;
      AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
      AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
      const AscendC::DataCopyExtParams vector{1, static_cast<uint32_t>(n * sizeof(IdT)), 0, 0, 0};
      const AscendC::DataCopyExtParams scalar{1, sizeof(IdT), 0, 0, 0};
      AscendC::DataCopyPad(rows, rows_gm_[row_vector ? base : 0], row_vector ? vector : scalar, pad);
      AscendC::DataCopyPad(cols, cols_gm_[col_vector ? base : 0], col_vector ? vector : scalar, pad);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
      for (uint32_t batch = 0; batch < n; batch += kBatch) {
        const uint32_t qn = n - batch < kBatch ? n - batch : kBatch;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        // 初始化未命中槽与各行的首段搬入并行。
        if constexpr (!Weighted && !ExplicitIds) {
          AscendC::Duplicate<int32_t>(result.template ReinterpretCast<int32_t>()[batch * out_words], -1, qn * out_words);
        } else if constexpr (!Weighted || ExplicitIds)
          AscendC::Duplicate<int32_t>(eid_buf_.Get<int32_t>(), -1, kBatch * 32 / 4);
        if constexpr (Weighted) FillValues(value_slots);
#pragma unroll 4
        for (uint32_t i = 0; i < qn; ++i) {
          const IdT r = rows.GetValue(row_vector ? batch + i : 0);
          const IdT c = cols.GetValue(col_vector ? batch + i : 0);
          matrix.LoadHead(r, c, row_data[i * kRow], starts, ends, i);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        heads_.CompareRows(row_data, cols[col_vector ? batch : 0], qn, col_vector);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (uint32_t i = 0; i < qn; ++i) {
          const IdT start = starts.GetValue(i), stop = ends.GetValue(i);
          const uint32_t take = stop - start < kRow ? stop - start : kRow;
          if (!take) continue;
          IdT found = -1;
          const int32_t match = heads_.First(i, take);
          if (match >= 0) found = start + match;
          // 首段未命中才继续扫描长行，保持默认无序 CSR 语义。
          if (found < 0 && stop - start > kRow)
            found = SearchTail(start + take, stop, cols.GetValue(col_vector ? batch + i : 0));
          if (found >= 0) {
            if constexpr (ExplicitIds) {
              AscendC::DataCopyPad(eid_slots[i * (32 / sizeof(IdT))], data_gm_[found], scalar, pad);
            } else if constexpr (Weighted) {
              AscendC::DataCopyPad(value_slots[i * (32 / sizeof(OutT))], weights_gm_[found], valueCopy, valuePad);
            } else {
              result.SetValue(batch + i, found);
            }
          }
        }
        if constexpr (Weighted && ExplicitIds) {
          AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
#pragma unroll 4
          for (uint32_t i = 0; i < qn; ++i) {
            const IdT eid = eid_slots.GetValue(i * (32 / sizeof(IdT)));
            if (eid >= 0)
              AscendC::DataCopyPad(value_slots[i * (32 / sizeof(OutT))], weights_gm_[eid], valueCopy, valuePad);
          }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        if constexpr (Weighted) {
          AscendC::Gather(result.template ReinterpretCast<int32_t>()[batch * out_words],
                 value_slots.template ReinterpretCast<int32_t>(), offsets, 0, qn * out_words);
        } else if constexpr (ExplicitIds) {
          AscendC::Gather(result.template ReinterpretCast<int32_t>()[batch * out_words],
                 eid_slots.template ReinterpretCast<int32_t>(), offsets, 0, qn * out_words);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
      }
      AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
      AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
      AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(n * sizeof(OutT)), 0, 0, 0};
      AscendC::DataCopyPad(out_gm_[base], result, cp);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
  }
  // 未在首段命中时继续扫描长行。
  __aicore__ inline IdT SearchTail(IdT begin, IdT end, IdT col) {
    using Tail = TailMatches<IdT>;
    for (IdT pos = begin; pos < end;) {
      const uint32_t n = end - pos < Tail::kScan ? end - pos : Tail::kScan;
      tail_.Scan(row_buf_.Get<IdT>(), idx_gm_, pos, col, n);
      for (uint32_t g = 0; g * Tail::kSpan < n; ++g) {
        const uint64_t bits = tail_.Get(g, n);
        if (bits) return pos + g * Tail::kSpan + AscendC::GetSFFValue<1>(bits) / Tail::kWords;
      }
      pos += n;
    }
    return -1;
  }
  // 把命中 EID 或权重整理为对齐的写回缓冲区。
  template <typename T>
  __aicore__ inline void FillValues(AscendC::LocalTensor<T> buffer) {
    constexpr uint32_t nwords = kBatch * 32 / 4;
    auto words = buffer.template ReinterpretCast<int32_t>();
    AscendC::Duplicate<int32_t>(words, static_cast<int32_t>(filler_), nwords);
    if constexpr (sizeof(T) == 8) {
      AscendC::PipeBarrier<PIPE_V>();
      uint64_t mask[1] = {0xAAAAAAAAAAAAAAAAULL};
      AscendC::Duplicate<int32_t>(words, static_cast<int32_t>(static_cast<uint64_t>(filler_) >> 32), mask, nwords / 64, 1, 8);
    }
  }
  AscendC::GlobalTensor<IdT> ptr_gm_, idx_gm_, data_gm_, rows_gm_, cols_gm_;
  AscendC::GlobalTensor<OutT> weights_gm_, out_gm_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ptr_buf_, rows_buf_, cols_buf_, out_buf_, row_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> start_buf_, end_buf_;
  HeadMatches<IdT, kBatch> heads_;
  TailMatches<IdT> tail_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> eid_buf_, value_buf_, field_offsets_buf_;
  uint64_t num_cols_, begin_, end_;
  uint32_t num_rows_, row_stride_, col_stride_, has_data_;
  bool cache_ptr_;
  OutT filler_;
};
}
#define GET_DATA_ENTRY(NAME, ID, OUT, WEIGHTED) \
extern "C" __global__ __aicore__ void NAME( \
    GM_ADDR ptr, GM_ADDR idx, GM_ADDR data, GM_ADDR rows, GM_ADDR cols, GM_ADDR weights, GM_ADDR out, \
    uint32_t num_rows, uint64_t num_cols, uint64_t count, uint32_t row_stride, uint32_t col_stride, \
    uint32_t has_data, uint64_t filler) { \
  AscendC::TPipe pipe; \
  KernelLookup<ID, OUT, WEIGHTED> op; \
  op.Init(ptr, idx, data, rows, cols, weights, out, num_rows, num_cols, count, row_stride, col_stride, has_data, filler, &pipe); \
  op.Process(); \
}
GET_DATA_ENTRY(csr_get_data_int32, int32_t, int32_t, false)
GET_DATA_ENTRY(csr_get_data_int64, int64_t, int64_t, false)
GET_DATA_ENTRY(csr_get_data_weighted_int32, int32_t, int32_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_int64, int64_t, int32_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_f64_int32, int32_t, int64_t, true)
GET_DATA_ENTRY(csr_get_data_weighted_f64_int64, int64_t, int64_t, true)
#undef GET_DATA_ENTRY
