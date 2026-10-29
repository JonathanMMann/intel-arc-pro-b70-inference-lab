#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <cstdlib>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <torch/library.h>

namespace {

constexpr int kBlock = 128;
constexpr int kRecordBytes = 34;
constexpr int kSubgroup = 16;
namespace matrix = sycl::ext::oneapi::experimental::matrix;

// Decode-specialized FWHT for the prevalent 5120-wide Bonsai activations.
// One workgroup processes all five independent 1024-wide blocks of a row
// serially, avoiding global temporary tensors and cross-workgroup indexing.
at::Tensor fwht_5120_xpu(const at::Tensor& activations, const at::Tensor& signs) {
  TORCH_CHECK(activations.is_xpu() && signs.is_xpu() && activations.is_contiguous() && signs.is_contiguous(),
              "FWHT tensors must be contiguous XPU tensors");
  TORCH_CHECK(activations.scalar_type() == at::kFloat && signs.scalar_type() == at::kFloat &&
              activations.dim() == 2 && activations.size(1) == 5120 && signs.numel() == 5120,
              "native FWHT requires FP32 [M,5120] activations and signs");
  auto output = at::empty_like(activations);
  const float* in = activations.data_ptr<float>(); const float* sign = signs.data_ptr<float>();
  float* out = output.data_ptr<float>(); const int64_t m = activations.size(0);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> tile(sycl::range<1>(1024), cgh);
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(m * 256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
      const int64_t row = item.get_group(0); const int lane = item.get_local_id(0);
      const int64_t row_base = row * 5120;
      for (int block = 0; block < 5; ++block) {
        const int64_t offset = row_base + block * 1024;
        for (int i = lane; i < 1024; i += 256) tile[i] = in[offset + i] * sign[block * 1024 + i];
        item.barrier(sycl::access::fence_space::local_space);
        for (int stride = 1; stride < 1024; stride <<= 1) {
          for (int pair = lane; pair < 512; pair += 256) {
            const int base = (pair / stride) * (stride * 2) + (pair % stride);
            const float left = tile[base], right = tile[base + stride];
            tile[base] = left + right; tile[base + stride] = left - right;
          }
          item.barrier(sycl::access::fence_space::local_space);
        }
        for (int i = lane; i < 1024; i += 256) out[offset + i] = tile[i] * 0.03125f;
        item.barrier(sycl::access::fence_space::local_space);
      }
    });
  });
  return output;
}

// Same per-row construction for GDN's grouped 6144-wide activation transform.
at::Tensor fwht_6144_xpu(const at::Tensor& activations, const at::Tensor& signs) {
  TORCH_CHECK(activations.is_xpu() && signs.is_xpu() && activations.is_contiguous() && signs.is_contiguous(),
              "FWHT tensors must be contiguous XPU tensors");
  TORCH_CHECK(activations.scalar_type() == at::kFloat && signs.scalar_type() == at::kFloat &&
              activations.dim() == 2 && activations.size(1) == 6144 && signs.numel() == 6144,
              "native FWHT requires FP32 [M,6144] activations and signs");
  auto output = at::empty_like(activations);
  const float* in = activations.data_ptr<float>(); const float* sign = signs.data_ptr<float>();
  float* out = output.data_ptr<float>(); const int64_t m = activations.size(0);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> tile(sycl::range<1>(1024), cgh);
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(m * 256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
      const int64_t row = item.get_group(0); const int lane = item.get_local_id(0);
      const int64_t row_base = row * 6144;
      for (int block = 0; block < 6; ++block) {
        const int64_t offset = row_base + block * 1024;
        for (int i = lane; i < 1024; i += 256) tile[i] = in[offset + i] * sign[block * 1024 + i];
        item.barrier(sycl::access::fence_space::local_space);
        for (int stride = 1; stride < 1024; stride <<= 1) {
          for (int pair = lane; pair < 512; pair += 256) {
            const int base = (pair / stride) * (stride * 2) + (pair % stride);
            const float left = tile[base], right = tile[base + stride];
            tile[base] = left + right; tile[base + stride] = left - right;
          }
          item.barrier(sycl::access::fence_space::local_space);
        }
        for (int i = lane; i < 1024; i += 256) out[offset + i] = tile[i] * 0.03125f;
        item.barrier(sycl::access::fence_space::local_space);
      }
    });
  });
  return output;
}

// The MLP gate/up projection is 17 independent 1024-wide FWHT blocks.  Like
// the narrower paths above, this deliberately has one workgroup per row and
// a fixed 4 KiB local tile: it never allocates an MxK global staging tensor.
at::Tensor fwht_17408_xpu(const at::Tensor& activations, const at::Tensor& signs) {
  TORCH_CHECK(activations.is_xpu() && signs.is_xpu() && activations.is_contiguous() && signs.is_contiguous(),
              "FWHT tensors must be contiguous XPU tensors");
  TORCH_CHECK(activations.scalar_type() == at::kFloat && signs.scalar_type() == at::kFloat &&
              activations.dim() == 2 && activations.size(1) == 17408 && signs.numel() == 17408,
              "native FWHT requires FP32 [M,17408] activations and signs");
  auto output = at::empty_like(activations);
  const float* in = activations.data_ptr<float>(); const float* sign = signs.data_ptr<float>();
  float* out = output.data_ptr<float>(); const int64_t m = activations.size(0);
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> tile(sycl::range<1>(1024), cgh);
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(m * 256), sycl::range<1>(256)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
      const int64_t row = item.get_group(0); const int lane = item.get_local_id(0);
      const int64_t row_base = row * 17408;
      for (int block = 0; block < 17; ++block) {
        const int64_t offset = row_base + block * 1024;
        for (int i = lane; i < 1024; i += 256) tile[i] = in[offset + i] * sign[block * 1024 + i];
        item.barrier(sycl::access::fence_space::local_space);
        for (int stride = 1; stride < 1024; stride <<= 1) {
          for (int pair = lane; pair < 512; pair += 256) {
            const int base = (pair / stride) * (stride * 2) + (pair % stride);
            const float left = tile[base], right = tile[base + stride];
            tile[base] = left + right; tile[base + stride] = left - right;
          }
          item.barrier(sycl::access::fence_space::local_space);
        }
        for (int i = lane; i < 1024; i += 256) out[offset + i] = tile[i] * 0.03125f;
        item.barrier(sycl::access::fence_space::local_space);
      }
    });
  });
  return output;
}

template <typename scalar_t>
void launch_pq2_linear_decode(const at::Tensor& activations,
                              const at::Tensor& packed_weight,
                              at::Tensor& output, const int64_t* row_map = nullptr) {
  const auto m = activations.numel() / activations.size(-1);
  const auto k = activations.size(-1);
  const auto n = packed_weight.size(0);
  const auto groups = k / kBlock;
  const auto* a = activations.data_ptr<scalar_t>();
  const auto* w = packed_weight.data_ptr<uint8_t>();
  auto* out = output.data_ptr<scalar_t>();
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  // A decode row has M=1 but can have a very large N (the 248,320-row output
  // head).  Split K/128 records across the 16 Xe2 subgroup lanes and reduce
  // their FP32 partials.  This consumes the same packed bytes as the scalar
  // path while removing the serial 5,120-element traversal per output.
  queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(m * n * kSubgroup),
                        sycl::range<1>(kSubgroup)),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
    const auto index = item.get_group(0);
    const auto row = index / n;
    const auto col = index % n;
    const auto lane = item.get_local_id(0);
    float sum = 0.0f;
    const auto physical_col = row_map == nullptr ? col : row_map[col];
    const auto* weight_row = w + physical_col * groups * kRecordBytes;
    const auto* activation_row = a + row * k;
    for (int group = lane; group < groups; group += kSubgroup) {
      const auto* record = weight_row + group * kRecordBytes;
      const uint16_t scale_bits = uint16_t(record[0]) | (uint16_t(record[1]) << 8);
      const float scale = float(sycl::bit_cast<sycl::half>(scale_bits));
      for (int byte = 0; byte < 32; ++byte) {
        const uint8_t packed = record[2 + byte];
        const int base = group * kBlock + byte * 4;
        sum += scale * float(int(packed & 3) - 1) * float(activation_row[base]);
        sum += scale * float(int((packed >> 2) & 3) - 1) * float(activation_row[base + 1]);
        sum += scale * float(int((packed >> 4) & 3) - 1) * float(activation_row[base + 2]);
        sum += scale * float(int((packed >> 6) & 3) - 1) * float(activation_row[base + 3]);
      }
    }
    const float result = sycl::reduce_over_group(item.get_sub_group(), sum,
                                                  sycl::plus<float>());
    if (lane == 0) {
      out[index] = scalar_t(result);
    }
  });
}

// Default B70 decode unpacker.  PQ2 records are 34 bytes and therefore each
// payload starts at an even address: the two-byte FP16 scale followed by the
// 32-byte code stream.  Reading code bytes in uint16 pairs cuts the number of
// global payload loads in half while retaining exactly the original packed
// layout and FP32 accumulation.
template <typename scalar_t>
void launch_pq2_linear_decode_u16(const at::Tensor& activations,
                                  const at::Tensor& packed_weight,
                                  at::Tensor& output,
                                  const int64_t* row_map = nullptr) {
  static_assert(kRecordBytes % alignof(uint16_t) == 0);
  const auto m = activations.numel() / activations.size(-1);
  const auto k = activations.size(-1);
  const auto n = packed_weight.size(0);
  const auto groups = k / kBlock;
  const auto* a = activations.data_ptr<scalar_t>();
  const auto* w = packed_weight.data_ptr<uint8_t>();
  auto* out = output.data_ptr<scalar_t>();
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(m * n * kSubgroup),
                        sycl::range<1>(kSubgroup)),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
    const auto index = item.get_group(0);
    const auto row = index / n;
    const auto col = index % n;
    const auto lane = item.get_local_id(0);
    float sum = 0.0f;
    const auto physical_col = row_map == nullptr ? col : row_map[col];
    const auto* weight_row = w + physical_col * groups * kRecordBytes;
    const auto* activation_row = a + row * k;
    for (int group = lane; group < groups; group += kSubgroup) {
      const auto* record = weight_row + group * kRecordBytes;
      const uint16_t scale_bits = uint16_t(record[0]) | (uint16_t(record[1]) << 8);
      const float scale = float(sycl::bit_cast<sycl::half>(scale_bits));
      const auto* packed_pairs = reinterpret_cast<const uint16_t*>(record + 2);
      for (int pair = 0; pair < 16; ++pair) {
        const uint16_t codes = packed_pairs[pair];
        const uint8_t lo = uint8_t(codes);
        const uint8_t hi = uint8_t(codes >> 8);
        const int base = group * kBlock + pair * 8;
        sum += scale * float(int(lo & 3) - 1) * float(activation_row[base]);
        sum += scale * float(int((lo >> 2) & 3) - 1) * float(activation_row[base + 1]);
        sum += scale * float(int((lo >> 4) & 3) - 1) * float(activation_row[base + 2]);
        sum += scale * float(int((lo >> 6) & 3) - 1) * float(activation_row[base + 3]);
        sum += scale * float(int(hi & 3) - 1) * float(activation_row[base + 4]);
        sum += scale * float(int((hi >> 2) & 3) - 1) * float(activation_row[base + 5]);
        sum += scale * float(int((hi >> 4) & 3) - 1) * float(activation_row[base + 6]);
        sum += scale * float(int((hi >> 6) & 3) - 1) * float(activation_row[base + 7]);
      }
    }
    const float result = sycl::reduce_over_group(item.get_sub_group(), sum,
                                                  sycl::plus<float>());
    if (lane == 0) out[index] = scalar_t(result);
  });
}

// Experimental FP32 decode variant.  The normal one-token Bonsai path reaches
// this operator after FWHT, so its activation rows are FP32 and naturally
// 16-byte aligned.  Load each eight-activation PQ2 code pair as two vec4s,
// while leaving the 34-byte model records exactly as stored.  This is kept
// opt-in until it has passed the FP32 oracle and an interleaved B70 benchmark.
void launch_pq2_linear_decode_u16_vec4_fp32(const at::Tensor& activations,
                                            const at::Tensor& packed_weight,
                                            at::Tensor& output,
                                            const int64_t* row_map = nullptr) {
  const auto m = activations.numel() / activations.size(-1);
  const auto k = activations.size(-1);
  const auto n = packed_weight.size(0);
  const auto groups = k / kBlock;
  const auto* a = activations.data_ptr<float>();
  const auto* w = packed_weight.data_ptr<uint8_t>();
  auto* out = output.data_ptr<float>();
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(m * n * kSubgroup),
                        sycl::range<1>(kSubgroup)),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
    const auto index = item.get_group(0);
    const auto row = index / n;
    const auto col = index % n;
    const auto lane = item.get_local_id(0);
    float sum = 0.0f;
    const auto physical_col = row_map == nullptr ? col : row_map[col];
    const auto* weight_row = w + physical_col * groups * kRecordBytes;
    const auto* activation_row = a + row * k;
    for (int group = lane; group < groups; group += kSubgroup) {
      const auto* record = weight_row + group * kRecordBytes;
      const uint16_t scale_bits = uint16_t(record[0]) | (uint16_t(record[1]) << 8);
      const float scale = float(sycl::bit_cast<sycl::half>(scale_bits));
      const auto* packed_pairs = reinterpret_cast<const uint16_t*>(record + 2);
      for (int pair = 0; pair < 16; ++pair) {
        const uint16_t codes = packed_pairs[pair];
        const uint8_t lo = uint8_t(codes);
        const uint8_t hi = uint8_t(codes >> 8);
        const int base = group * kBlock + pair * 8;
        sycl::vec<float, 4> first;
        sycl::vec<float, 4> second;
        first.load(0, activation_row + base);
        second.load(0, activation_row + base + 4);
        sum += scale * float(int(lo & 3) - 1) * first[0];
        sum += scale * float(int((lo >> 2) & 3) - 1) * first[1];
        sum += scale * float(int((lo >> 4) & 3) - 1) * first[2];
        sum += scale * float(int((lo >> 6) & 3) - 1) * first[3];
        sum += scale * float(int(hi & 3) - 1) * second[0];
        sum += scale * float(int((hi >> 2) & 3) - 1) * second[1];
        sum += scale * float(int((hi >> 4) & 3) - 1) * second[2];
        sum += scale * float(int((hi >> 6) & 3) - 1) * second[3];
      }
    }
    const float result = sycl::reduce_over_group(item.get_sub_group(), sum,
                                                  sycl::plus<float>());
    if (lane == 0) out[index] = result;
  });
}

template <typename scalar_t>
void launch_pq2_linear_prefill(const at::Tensor& activations,
                               const at::Tensor& packed_weight,
                               at::Tensor& output, const int64_t* row_map = nullptr) {
  // One subgroup owns a column and a short run of rows.  Keeping this below
  // the 32-row experiment avoids register spills on Xe2 while still reusing
  // each packed 34-byte PQ2 record across multiple activation rows.
  constexpr int kMTile = 16;
  const auto m = activations.numel() / activations.size(-1);
  const auto k = activations.size(-1);
  const auto n = packed_weight.size(0);
  const auto groups = k / kBlock;
  const auto m_tiles = (m + kMTile - 1) / kMTile;
  const auto* a = activations.data_ptr<scalar_t>();
  const auto* w = packed_weight.data_ptr<uint8_t>();
  auto* out = output.data_ptr<scalar_t>();
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(m_tiles * n * kSubgroup),
                        sycl::range<1>(kSubgroup)),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
    const auto tile_index = item.get_group(0);
    const auto m_tile = tile_index / n;
    const auto col = tile_index % n;
    const auto lane = item.get_local_id(0);
    float sums[kMTile] = {};
    const auto physical_col = row_map == nullptr ? col : row_map[col];
    const auto* weight_row = w + physical_col * groups * kRecordBytes;
    for (int group = lane; group < groups; group += kSubgroup) {
      const auto* record = weight_row + group * kRecordBytes;
      const uint16_t scale_bits = uint16_t(record[0]) | (uint16_t(record[1]) << 8);
      const float scale = float(sycl::bit_cast<sycl::half>(scale_bits));
      for (int byte = 0; byte < 32; ++byte) {
        const uint8_t packed = record[2 + byte];
        const int base = group * kBlock + byte * 4;
        const float values[4] = {
            scale * float(int(packed & 3) - 1),
            scale * float(int((packed >> 2) & 3) - 1),
            scale * float(int((packed >> 4) & 3) - 1),
            scale * float(int((packed >> 6) & 3) - 1)};
        for (int r = 0; r < kMTile; ++r) {
          const int row = m_tile * kMTile + r;
          if (row < m) {
            const auto* activation_row = a + row * k + base;
            sums[r] += values[0] * float(activation_row[0]);
            sums[r] += values[1] * float(activation_row[1]);
            sums[r] += values[2] * float(activation_row[2]);
            sums[r] += values[3] * float(activation_row[3]);
          }
        }
      }
    }
    auto sg = item.get_sub_group();
    for (int r = 0; r < kMTile; ++r) {
      const float result = sycl::reduce_over_group(sg, sums[r], sycl::plus<float>());
      const int row = m_tile * kMTile + r;
      if (lane == 0 && row < m) {
        out[row * n + col] = scalar_t(result);
      }
    }
  });
}

// Xe2 DPAS prefill path.  A workgroup owns a 16x16 output tile (two 8x16
// subgroup tiles).  It stages one complete K=128 PQ2 record tile in SLM;
// the source records stay packed in global memory and no expanded model-weight
// allocation exists.
void launch_pq2_linear_prefill_dpas(const at::Tensor& activations,
                                    const at::Tensor& packed_weight,
                                    at::Tensor& output, const int64_t* row_map = nullptr) {
  constexpr int kSubgroupsPerWG = 2;
  constexpr int kSubgroupMTile = 8;
  constexpr int kWGMTile = kSubgroupsPerWG * kSubgroupMTile;
  constexpr int kNTile = 16;
  constexpr int kKTile = 16;
  constexpr int kKStage = kBlock;
  const auto m = activations.size(0);
  const auto k = activations.size(1);
  const auto n = packed_weight.size(0);
  const auto groups = k / kBlock;
  const auto* a = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(
      activations.data_ptr<at::BFloat16>());
  const auto* w = packed_weight.data_ptr<uint8_t>();
  auto* out = reinterpret_cast<sycl::ext::oneapi::bfloat16*>(
      output.data_ptr<at::BFloat16>());
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  const auto m_tiles = m / kWGMTile;
  const auto n_tiles = n / kNTile;

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<sycl::ext::oneapi::bfloat16, 1> weight_tile(
        sycl::range<1>(kKStage * kNTile), cgh);
    sycl::local_accessor<float, 1> result_tile(
        sycl::range<1>(kWGMTile * kNTile), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(sycl::range<1>(m_tiles * n_tiles *
                                         kSubgroup * kSubgroupsPerWG),
                          sycl::range<1>(kSubgroup * kSubgroupsPerWG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(kSubgroup)]] {
      const int tile = item.get_group(0);
      const int mt = tile / n_tiles;
      const int nt = tile % n_tiles;
      const int local_id = item.get_local_id(0);
      const int subgroup = local_id / kSubgroup;
      const int lane = local_id % kSubgroup;
      const int row = mt * kWGMTile + subgroup * kSubgroupMTile;
      const int col = nt * kNTile;
      auto sg = item.get_sub_group();
      using bf16 = sycl::ext::oneapi::bfloat16;
      matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::a, kSubgroupMTile,
                           kKTile, matrix::layout::row_major> ma;
      matrix::joint_matrix<sycl::sub_group, bf16, matrix::use::b, kKTile,
                           kNTile, matrix::layout::row_major> mb;
      matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator,
                           kSubgroupMTile, kNTile> mc;
      matrix::joint_matrix_fill(sg, mc, 0.0f);

      for (int kb = 0; kb < k; kb += kKStage) {
        // One thread expands one complete 34-byte record.  The eight DPAS
        // slices below reuse the same SLM data instead of rereading its scale
        // and packed bytes for every K=16 matrix operation.
        for (int nc = local_id; nc < kNTile;
             nc += kSubgroup * kSubgroupsPerWG) {
          const auto mapped_col = row_map == nullptr ? col + nc : row_map[col + nc];
          const auto* record = w + mapped_col * groups * kRecordBytes
              + (kb / kBlock) * kRecordBytes;
          const uint16_t scale_bits = uint16_t(record[0]) | (uint16_t(record[1]) << 8);
          const float scale = float(sycl::bit_cast<sycl::half>(scale_bits));
          for (int byte = 0; byte < 32; ++byte) {
            const uint8_t packed = record[2 + byte];
            const int base = byte * 4;
            weight_tile[(base + 0) * kNTile + nc] =
                bf16(scale * float(int(packed & 3) - 1));
            weight_tile[(base + 1) * kNTile + nc] =
                bf16(scale * float(int((packed >> 2) & 3) - 1));
            weight_tile[(base + 2) * kNTile + nc] =
                bf16(scale * float(int((packed >> 4) & 3) - 1));
            weight_tile[(base + 3) * kNTile + nc] =
                bf16(scale * float(int((packed >> 6) & 3) - 1));
          }
        }
        item.barrier(sycl::access::fence_space::local_space);
        for (int ks = 0; ks < kKStage; ks += kKTile) {
          auto ap = sycl::multi_ptr<const bf16, sycl::access::address_space::global_space>(
              a + row * k + kb + ks);
          auto bp = sycl::multi_ptr<bf16, sycl::access::address_space::local_space>(
              weight_tile.get_pointer() + ks * kNTile);
          matrix::joint_matrix_load(sg, ma, ap, k);
          matrix::joint_matrix_load(sg, mb, bp, kNTile);
          matrix::joint_matrix_mad(sg, mc, ma, mb, mc);
        }
        item.barrier(sycl::access::fence_space::local_space);
      }
      auto cp = sycl::multi_ptr<float, sycl::access::address_space::local_space>(
          result_tile.get_pointer() + subgroup * kSubgroupMTile * kNTile);
      matrix::joint_matrix_store(sg, mc, cp, kNTile, matrix::layout::row_major);
      item.barrier(sycl::access::fence_space::local_space);
      for (int linear = lane; linear < kSubgroupMTile * kNTile; linear += kSubgroup) {
        out[(row + linear / kNTile) * n + col + linear % kNTile] =
            bf16(result_tile[subgroup * kSubgroupMTile * kNTile + linear]);
      }
    });
  });
}

at::Tensor pq2_linear_xpu(const at::Tensor& activations,
                          const at::Tensor& packed_weight) {
  TORCH_CHECK(activations.is_xpu(), "activations must be on XPU");
  TORCH_CHECK(packed_weight.is_xpu(), "packed_weight must be on XPU");
  TORCH_CHECK(activations.is_contiguous(), "activations must be contiguous");
  TORCH_CHECK(packed_weight.is_contiguous(), "packed_weight must be contiguous");
  TORCH_CHECK(packed_weight.scalar_type() == at::kByte,
              "PQ2_0 weights must be uint8");
  TORCH_CHECK(activations.dim() == 2, "activations must be [M, K]");
  TORCH_CHECK(activations.size(1) % kBlock == 0, "K must be divisible by 128");
  TORCH_CHECK(packed_weight.size(1) == activations.size(1) / kBlock * kRecordBytes,
              "packed PQ2_0 row width does not match K");
  auto output = at::empty({activations.size(0), packed_weight.size(0)},
                          activations.options());
  if (activations.scalar_type() == at::kBFloat16 && activations.size(0) > 1 &&
      activations.size(0) % 16 == 0 && packed_weight.size(0) % 16 == 0) {
    launch_pq2_linear_prefill_dpas(activations, packed_weight, output);
    return output;
  }
  // The paired decode is accepted on B70; retain the original byte path as a
  // narrowly scoped diagnostic escape hatch for future compiler/device audits.
  const bool use_u16_decode = std::getenv("BONSAI_PQ2_DECODE_DIRECT_BYTES") == nullptr;
  const bool use_vec4_fp32 = std::getenv("BONSAI_PQ2_DECODE_VEC4") != nullptr;
  AT_DISPATCH_SWITCH(activations.scalar_type(), "pq2_linear_xpu", AT_DISPATCH_CASE(at::kBFloat16, [&] {
    activations.size(0) == 1 ? (use_u16_decode ? launch_pq2_linear_decode_u16<at::BFloat16>(activations, packed_weight, output) : launch_pq2_linear_decode<at::BFloat16>(activations, packed_weight, output)) : launch_pq2_linear_prefill<at::BFloat16>(activations, packed_weight, output);
  }) AT_DISPATCH_CASE(at::kHalf, [&] {
    activations.size(0) == 1 ? (use_u16_decode ? launch_pq2_linear_decode_u16<at::Half>(activations, packed_weight, output) : launch_pq2_linear_decode<at::Half>(activations, packed_weight, output)) : launch_pq2_linear_prefill<at::Half>(activations, packed_weight, output);
  }) AT_DISPATCH_CASE(at::kFloat, [&] {
    activations.size(0) == 1 ? (use_vec4_fp32 ? launch_pq2_linear_decode_u16_vec4_fp32(activations, packed_weight, output) : (use_u16_decode ? launch_pq2_linear_decode_u16<float>(activations, packed_weight, output) : launch_pq2_linear_decode<float>(activations, packed_weight, output))) : launch_pq2_linear_prefill<float>(activations, packed_weight, output);
  }));
  return output;
}

at::Tensor pq2_linear_rows_xpu(const at::Tensor& activations,
                               const at::Tensor& packed_weight,
                               const at::Tensor& row_map) {
  TORCH_CHECK(row_map.is_xpu() && row_map.scalar_type() == at::kLong &&
              row_map.is_contiguous() && row_map.dim() == 1 &&
              row_map.numel() == packed_weight.size(0),
              "row map must be contiguous XPU int64 [N]");
  const auto* map = row_map.data_ptr<int64_t>();
  auto output = at::empty({activations.size(0), packed_weight.size(0)}, activations.options());
  if (activations.scalar_type() == at::kBFloat16 && activations.size(0) > 1 &&
      activations.size(0) % 16 == 0 && packed_weight.size(0) % 16 == 0) {
    launch_pq2_linear_prefill_dpas(activations, packed_weight, output, map);
    return output;
  }
  const bool use_u16_decode = std::getenv("BONSAI_PQ2_DECODE_DIRECT_BYTES") == nullptr;
  const bool use_vec4_fp32 = std::getenv("BONSAI_PQ2_DECODE_VEC4") != nullptr;
  AT_DISPATCH_SWITCH(activations.scalar_type(), "pq2_linear_rows_xpu", AT_DISPATCH_CASE(at::kBFloat16, [&] {
    activations.size(0) == 1 ? (use_u16_decode ? launch_pq2_linear_decode_u16<at::BFloat16>(activations, packed_weight, output, map) : launch_pq2_linear_decode<at::BFloat16>(activations, packed_weight, output, map)) : launch_pq2_linear_prefill<at::BFloat16>(activations, packed_weight, output, map);
  }) AT_DISPATCH_CASE(at::kHalf, [&] {
    activations.size(0) == 1 ? (use_u16_decode ? launch_pq2_linear_decode_u16<at::Half>(activations, packed_weight, output, map) : launch_pq2_linear_decode<at::Half>(activations, packed_weight, output, map)) : launch_pq2_linear_prefill<at::Half>(activations, packed_weight, output, map);
  }) AT_DISPATCH_CASE(at::kFloat, [&] {
    activations.size(0) == 1 ? (use_vec4_fp32 ? launch_pq2_linear_decode_u16_vec4_fp32(activations, packed_weight, output, map) : (use_u16_decode ? launch_pq2_linear_decode_u16<float>(activations, packed_weight, output, map) : launch_pq2_linear_decode<float>(activations, packed_weight, output, map))) : launch_pq2_linear_prefill<float>(activations, packed_weight, output, map);
  }));
  return output;
}

// Correctness-first native GDN recurrence.  One 128-lane Xe2 workgroup owns
// one value head; each lane owns one state/output row and advances it across
// the token sequence.  This deliberately uses FP32 state and arithmetic, as
// does the Python oracle.  It neither expands PQ2 weights nor persists any
// additional model representation.
at::Tensor gdn_recurrence_xpu(const at::Tensor& q, const at::Tensor& k,
                              const at::Tensor& v, const at::Tensor& beta,
                              const at::Tensor& alpha,
                              const at::Tensor& a_log,
                              const at::Tensor& dt_bias,
                              const at::Tensor& state) {
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && beta.is_xpu() &&
              alpha.is_xpu() && a_log.is_xpu() && dt_bias.is_xpu() &&
              state.is_xpu(), "GDN tensors must be on XPU");
  TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat &&
              v.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat &&
              alpha.scalar_type() == at::kFloat && state.scalar_type() == at::kFloat,
              "native GDN recurrence requires FP32 tensors");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
              beta.is_contiguous() && alpha.is_contiguous() &&
              a_log.is_contiguous() && dt_bias.is_contiguous() && state.is_contiguous(),
              "native GDN tensors must be contiguous");
  TORCH_CHECK(q.dim() == 3 && k.sizes() == q.sizes() && v.sizes() == q.sizes(),
              "q/k/v must be [T, H, D] with equal shapes");
  const auto tokens = q.size(0);
  const auto heads = q.size(1);
  const auto width = q.size(2);
  TORCH_CHECK(width == 128, "native GDN currently requires head_dim=128");
  TORCH_CHECK(beta.sizes() == at::IntArrayRef({tokens, heads}) &&
              alpha.sizes() == beta.sizes(), "beta/alpha must be [T, H]");
  TORCH_CHECK(a_log.numel() == heads && dt_bias.numel() == heads,
              "A_log/dt_bias must have one value per head");
  TORCH_CHECK(state.sizes() == at::IntArrayRef({heads, width, width}),
              "state must be [H, 128, 128]");
  auto output = at::empty_like(q);
  const float* qp = q.data_ptr<float>();
  const float* kp = k.data_ptr<float>();
  const float* vp = v.data_ptr<float>();
  const float* bp = beta.data_ptr<float>();
  const float* ap = alpha.data_ptr<float>();
  const float* alogp = a_log.data_ptr<float>();
  const float* dtp = dt_bias.data_ptr<float>();
  float* sp = state.data_ptr<float>();
  float* op = output.data_ptr<float>();
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  queue.parallel_for(
      sycl::nd_range<1>(sycl::range<1>(heads * width), sycl::range<1>(width)),
      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
        // Eight subgroups cooperate on one head. A subgroup owns a state row
        // at a time, with its 16 lanes striding the 128 columns. This makes
        // both matrix-vector products subgroup reductions rather than serial
        // loops, while rows remain independent and need no workgroup barrier.
        const int head = item.get_group(0);
        const int subgroup = item.get_local_id(0) / 16;
        const int lane = item.get_local_id(0) % 16;
        const auto sg = item.get_sub_group();
        const float lambda = sycl::exp(alogp[head]);
        for (int t = 0; t < tokens; ++t) {
          const int base = (t * heads + head) * width;
          const float softplus = sycl::log1p(sycl::exp(ap[t * heads + head] + dtp[head]));
          const float decay = sycl::exp(-lambda * softplus);
          const float gate = 1.0f / (1.0f + sycl::exp(-bp[t * heads + head]));
          for (int row = subgroup; row < width; row += 8) {
            float* state_row = sp + (head * width + row) * width;
            float memory_partial = 0.0f;
            for (int col = lane; col < width; col += 16) {
              state_row[col] *= decay;
              memory_partial += state_row[col] * kp[base + col];
            }
            const float memory = sycl::reduce_over_group(
                sg, memory_partial, sycl::plus<float>());
            const float delta = (vp[base + row] - memory) * gate;
            float result_partial = 0.0f;
            for (int col = lane; col < width; col += 16) {
              state_row[col] += delta * kp[base + col];
              result_partial += state_row[col] * qp[base + col];
            }
            const float result = sycl::reduce_over_group(
                sg, result_partial, sycl::plus<float>());
            if (lane == 0) {
              op[base + row] = result;
            }
          }
        }
      });
  return output;
}

// Candidate variant for the exact same cyclic FP32 recurrence.  Each head's
// 128-element key and query vectors are invariant over its 128 state rows;
// stage them once per token in 1 KiB of local memory instead of rereading them
// from global memory for every row.  This is deliberately a distinct opt-in
// operator until full-model parity and timing prove it worthwhile.
at::Tensor gdn_recurrence_local_xpu(const at::Tensor& q, const at::Tensor& k,
                                    const at::Tensor& v, const at::Tensor& beta,
                                    const at::Tensor& alpha,
                                    const at::Tensor& a_log,
                                    const at::Tensor& dt_bias,
                                    const at::Tensor& state) {
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && beta.is_xpu() &&
              alpha.is_xpu() && a_log.is_xpu() && dt_bias.is_xpu() && state.is_xpu(),
              "GDN tensors must be on XPU");
  TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat &&
              v.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat &&
              alpha.scalar_type() == at::kFloat && state.scalar_type() == at::kFloat,
              "native GDN recurrence requires FP32 tensors");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
              beta.is_contiguous() && alpha.is_contiguous() &&
              a_log.is_contiguous() && dt_bias.is_contiguous() && state.is_contiguous(),
              "native GDN tensors must be contiguous");
  TORCH_CHECK(q.dim() == 3 && k.sizes() == q.sizes() && v.sizes() == q.sizes(),
              "q/k/v must be [T, H, D] with equal shapes");
  const auto tokens = q.size(0), heads = q.size(1), width = q.size(2);
  TORCH_CHECK(width == 128, "native GDN currently requires head_dim=128");
  TORCH_CHECK(beta.sizes() == at::IntArrayRef({tokens, heads}) && alpha.sizes() == beta.sizes(),
              "beta/alpha must be [T, H]");
  TORCH_CHECK(a_log.numel() == heads && dt_bias.numel() == heads,
              "A_log/dt_bias must have one value per head");
  TORCH_CHECK(state.sizes() == at::IntArrayRef({heads, width, width}),
              "state must be [H, 128, 128]");
  auto output = at::empty_like(q);
  const float* qp = q.data_ptr<float>(); const float* kp = k.data_ptr<float>();
  const float* vp = v.data_ptr<float>(); const float* bp = beta.data_ptr<float>();
  const float* ap = alpha.data_ptr<float>(); const float* alogp = a_log.data_ptr<float>();
  const float* dtp = dt_bias.data_ptr<float>(); float* sp = state.data_ptr<float>();
  float* op = output.data_ptr<float>(); auto& queue = c10::xpu::getCurrentXPUStream().queue();
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> key_tile(sycl::range<1>(128), cgh);
    sycl::local_accessor<float, 1> query_tile(sycl::range<1>(128), cgh);
    cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(heads * width), sycl::range<1>(width)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
      const int head = item.get_group(0), tid = item.get_local_id(0);
      const int subgroup = tid / 16, lane = tid % 16; const auto sg = item.get_sub_group();
      const float lambda = sycl::exp(alogp[head]);
      for (int t = 0; t < tokens; ++t) {
        const int base = (t * heads + head) * width;
        key_tile[tid] = kp[base + tid]; query_tile[tid] = qp[base + tid];
        item.barrier(sycl::access::fence_space::local_space);
        const float softplus = sycl::log1p(sycl::exp(ap[t * heads + head] + dtp[head]));
        const float decay = sycl::exp(-lambda * softplus);
        const float gate = 1.0f / (1.0f + sycl::exp(-bp[t * heads + head]));
        for (int row = subgroup; row < width; row += 8) {
          float* state_row = sp + (head * width + row) * width;
          float memory_partial = 0.0f;
          for (int col = lane; col < width; col += 16) {
            state_row[col] *= decay;
            memory_partial += state_row[col] * key_tile[col];
          }
          const float memory = sycl::reduce_over_group(sg, memory_partial, sycl::plus<float>());
          const float delta = (vp[base + row] - memory) * gate;
          float result_partial = 0.0f;
          for (int col = lane; col < width; col += 16) {
            state_row[col] += delta * key_tile[col];
            result_partial += state_row[col] * query_tile[col];
          }
          const float result = sycl::reduce_over_group(sg, result_partial, sycl::plus<float>());
          if (lane == 0) op[base + row] = result;
        }
        item.barrier(sycl::access::fence_space::local_space);
      }
    });
  });
  return output;
}

} // namespace

TORCH_LIBRARY(bonsai_xpu, m) {
  m.def("fwht_5120(Tensor activations, Tensor signs) -> Tensor");
  m.def("fwht_6144(Tensor activations, Tensor signs) -> Tensor");
  m.def("fwht_17408(Tensor activations, Tensor signs) -> Tensor");
  m.def("pq2_linear(Tensor activations, Tensor packed_weight) -> Tensor");
  m.def("pq2_linear_rows(Tensor activations, Tensor packed_weight, Tensor row_map) -> Tensor");
  m.def("gdn_recurrence(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor alpha, Tensor a_log, Tensor dt_bias, Tensor(a!) state) -> Tensor");
  m.def("gdn_recurrence_local(Tensor q, Tensor k, Tensor v, Tensor beta, Tensor alpha, Tensor a_log, Tensor dt_bias, Tensor(a!) state) -> Tensor");
}

TORCH_LIBRARY_IMPL(bonsai_xpu, XPU, m) {
  m.impl("fwht_5120", &fwht_5120_xpu);
  m.impl("fwht_6144", &fwht_6144_xpu);
  m.impl("fwht_17408", &fwht_17408_xpu);
  m.impl("pq2_linear", &pq2_linear_xpu);
  m.impl("pq2_linear_rows", &pq2_linear_rows_xpu);
  m.impl("gdn_recurrence", &gdn_recurrence_xpu);
  m.impl("gdn_recurrence_local", &gdn_recurrence_local_xpu);
}

// Shape-only implementations let Dynamo/FakeTensor trace the out-of-tree
// operators during vLLM XPU graph capture.  All returned tensors inherit the
// Meta device from their fake inputs, so these functions allocate neither XPU
// memory nor an expanded Bonsai weight representation.
at::Tensor fwht_meta(const at::Tensor& activations, const at::Tensor&) {
  return at::empty_like(activations);
}

at::Tensor pq2_linear_meta(const at::Tensor& activations,
                           const at::Tensor& packed_weight) {
  return at::empty_symint({activations.sym_size(0),
                           packed_weight.sym_size(0)}, activations.options());
}

at::Tensor pq2_linear_rows_meta(const at::Tensor& activations,
                                const at::Tensor& packed_weight,
                                const at::Tensor&) {
  return at::empty_symint({activations.sym_size(0),
                           packed_weight.sym_size(0)}, activations.options());
}

at::Tensor gdn_recurrence_meta(const at::Tensor& q, const at::Tensor&,
                               const at::Tensor&, const at::Tensor&,
                               const at::Tensor&, const at::Tensor&,
                               const at::Tensor&, const at::Tensor&) {
  return at::empty_like(q);
}

TORCH_LIBRARY_IMPL(bonsai_xpu, Meta, m) {
  m.impl("fwht_5120", &fwht_meta);
  m.impl("fwht_6144", &fwht_meta);
  m.impl("fwht_17408", &fwht_meta);
  m.impl("pq2_linear", &pq2_linear_meta);
  m.impl("pq2_linear_rows", &pq2_linear_rows_meta);
  m.impl("gdn_recurrence", &gdn_recurrence_meta);
  m.impl("gdn_recurrence_local", &gdn_recurrence_meta);
}
