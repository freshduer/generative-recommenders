// Fused tiled causal HSTU attention. C ABI, no libtorch.
//
// Same math as HSTU (SiLU(α QKᵀ)/N, then mask, then ·V).
//
// CPU claim is not the window skip — the GPU kernel already drops keys
// outside max_attn_len. HSTU scores have no row max/sum, so a K tile can
// be an ordinary GEMM instead of a FlashAttention-sized step. Tile edge
// is bits 16..23 of `schedule` (0=64, 1=128, 2=256, 3=512), picked to
// fill this core's 2 MiB L2. Pack gathers [T,H,D] into that GEMM;
// MKL cannot do that gather, and Triton never calls sgemm.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#define HSTU_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define HSTU_AVX2 1
#endif

extern "C" {
enum CBLAS_LAYOUT { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112 };

void cblas_sgemm(
    const CBLAS_LAYOUT layout,
    const CBLAS_TRANSPOSE transa,
    const CBLAS_TRANSPOSE transb,
    const int m,
    const int n,
    const int k,
    const float alpha,
    const float* a,
    const int lda,
    const float* b,
    const int ldb,
    const float beta,
    float* c,
    const int ldc);
}

namespace {

constexpr int kBR = 64;
constexpr int kBC = 64;
constexpr int kTileMax = 512;
constexpr int kDMax = 256;
constexpr int kMaxThreads = 256;
constexpr int64_t kSchedSkip = 0;
constexpr int64_t kSchedDense = 1;
constexpr int64_t kFlagNoPack = 1LL << 8;
constexpr int64_t kFlagScalarSilu = 1LL << 9;
constexpr int64_t kFlagAlwaysMask = 1LL << 10;
constexpr int64_t kFlagPackOnce = 1LL << 11;

struct TileProf {
  int64_t keep;
  int64_t window_zeroed;
  int64_t skip_window;
  int64_t skip_future;
  int64_t ns_pack;
  int64_t ns_qk;
  int64_t ns_silu;
  int64_t ns_av;
};

TileProf g_thr[kMaxThreads];
int g_profile = 0;

inline int64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000ll + static_cast<int64_t>(ts.tv_nsec);
}

inline TileProf& mine() {
  int tid = 0;
#ifdef _OPENMP
  tid = omp_get_thread_num();
#endif
  if (tid < 0 || tid >= kMaxThreads) {
    tid = 0;
  }
  return g_thr[tid];
}

inline int remap_id(int pos, int length, int contextual, int n_tgt) {
  int x = pos;
  if (contextual > 0) {
    x = x - contextual + 1;
    if (x < 0) {
      x = 0;
    }
  }
  int max_id = length;
  if (contextual > 0) {
    max_id = length - contextual + 1;
  }
  max_id -= n_tgt;
  if (n_tgt > 0 && x > max_id) {
    x = max_id;
  }
  return x;
}

inline bool keep_pair(
    int i,
    int j,
    int length,
    int max_attn_len,
    int contextual,
    int n_tgt) {
  const int ri = remap_id(i, length, contextual, n_tgt);
  const int ci = remap_id(j, length, contextual, n_tgt);
  const int dist = ri - ci;
  bool ok = (dist > 0) || (ri == ci);
  if (ok && max_attn_len > 0 && dist > max_attn_len) {
    ok = false;
  }
  if (!ok && contextual > 0) {
    int max_id = length - contextual + 1 - n_tgt;
    if (ri == 0 && ci < max_id) {
      ok = true;
    }
  }
  return ok;
}

#if defined(HSTU_AVX512)
inline __m512 exp512(__m512 x) {
  const __m512 ln2e = _mm512_set1_ps(1.4426950408889634f);
  const __m512 c0 = _mm512_set1_ps(1.0f);
  const __m512 c1 = _mm512_set1_ps(0.6931471805599453f);
  const __m512 c2 = _mm512_set1_ps(0.2402265069591007f);
  const __m512 c3 = _mm512_set1_ps(0.05550410866482158f);
  const __m512 c4 = _mm512_set1_ps(0.009618129107628477f);
  x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(87.0f));
  __m512 fx = _mm512_mul_ps(x, ln2e);
  __m512i xi = _mm512_cvtps_epi32(fx);
  __m512 frac = _mm512_sub_ps(fx, _mm512_cvtepi32_ps(xi));
  __m512 p = c4;
  p = _mm512_fmadd_ps(p, frac, c3);
  p = _mm512_fmadd_ps(p, frac, c2);
  p = _mm512_fmadd_ps(p, frac, c1);
  p = _mm512_fmadd_ps(p, frac, c0);
  __m512 two = _mm512_castsi512_ps(
      _mm512_slli_epi32(_mm512_add_epi32(xi, _mm512_set1_epi32(127)), 23));
  return _mm512_mul_ps(p, two);
}

inline __m512 silu512(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  __m512 den = _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), x)));
  return _mm512_div_ps(x, den);
}
#endif

inline float silu_scalar(float x) {
  return x / (1.f + std::exp(-x));
}

void silu_scale_scalar(float* scores, int br, int bc, int ldc, float inv_len) {
  for (int r = 0; r < br; ++r) {
    float* row = scores + r * ldc;
    for (int j = 0; j < bc; ++j) {
      row[j] = silu_scalar(row[j]) * inv_len;
    }
  }
}

void softmax_rows(float* scores, int br, int bc, int ldc) {
  for (int r = 0; r < br; ++r) {
    float* row = scores + r * ldc;
    float m = row[0];
    int j = 0;
#if defined(HSTU_AVX512)
    __m512 vmax = _mm512_set1_ps(-1.0e30f);
    for (; j + 16 <= bc; j += 16) {
      vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(row + j));
    }
    m = _mm512_reduce_max_ps(vmax);
#endif
    for (; j < bc; ++j) {
      m = std::max(m, row[j]);
    }
    j = 0;
    float sum = 0.f;
#if defined(HSTU_AVX512)
    __m512 vsum = _mm512_setzero_ps();
    const __m512 vm = _mm512_set1_ps(m);
    for (; j + 16 <= bc; j += 16) {
      __m512 e = exp512(_mm512_sub_ps(_mm512_loadu_ps(row + j), vm));
      _mm512_storeu_ps(row + j, e);
      vsum = _mm512_add_ps(vsum, e);
    }
    sum = _mm512_reduce_add_ps(vsum);
#endif
    for (; j < bc; ++j) {
      row[j] = std::exp(row[j] - m);
      sum += row[j];
    }
    const float inv = 1.f / sum;
    j = 0;
#if defined(HSTU_AVX512)
    const __m512 vinv = _mm512_set1_ps(inv);
    for (; j + 16 <= bc; j += 16) {
      _mm512_storeu_ps(row + j, _mm512_mul_ps(_mm512_loadu_ps(row + j), vinv));
    }
#endif
    for (; j < bc; ++j) {
      row[j] *= inv;
    }
  }
}

void silu_scale(float* scores, int br, int bc, int ldc, float inv_len) {
  for (int r = 0; r < br; ++r) {
    float* row = scores + r * ldc;
    int j = 0;
#if defined(HSTU_AVX512)
    const __m512 inv = _mm512_set1_ps(inv_len);
    for (; j + 16 <= bc; j += 16) {
      __m512 s = _mm512_loadu_ps(row + j);
      _mm512_storeu_ps(row + j, _mm512_mul_ps(silu512(s), inv));
    }
#endif
    for (; j < bc; ++j) {
      row[j] = silu_scalar(row[j]) * inv_len;
    }
  }
}

void apply_silu_mask(
    float* scores,
    int br,
    int bc,
    int ldc,
    int64_t i0,
    int k0,
    int length,
    float inv_len,
    int max_attn_len,
    int contextual,
    int n_tgt,
    bool force_scalar) {
  const bool simple = (max_attn_len <= 0 && contextual <= 0 && n_tgt <= 0);
  for (int r = 0; r < br; ++r) {
    const int i = static_cast<int>(i0 + r);
    float* row = scores + r * ldc;
    int j = 0;
#if defined(HSTU_AVX512)
    if (simple && !force_scalar) {
      const __m512 inv = _mm512_set1_ps(inv_len);
      for (; j + 16 <= bc; j += 16) {
        __m512 s = _mm512_loadu_ps(row + j);
        __m512 y = _mm512_mul_ps(silu512(s), inv);
        __m512i idx = _mm512_add_epi32(
            _mm512_set1_epi32(k0 + j),
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        __mmask16 keep = _mm512_cmple_epi32_mask(idx, _mm512_set1_epi32(i));
        y = _mm512_maskz_mov_ps(keep, y);
        _mm512_storeu_ps(row + j, y);
      }
    }
#endif
    for (; j < bc; ++j) {
      const int col = k0 + j;
      if (simple) {
        row[j] = (col > i) ? 0.f : silu_scalar(row[j]) * inv_len;
      } else if (!keep_pair(i, col, length, max_attn_len, contextual, n_tgt)) {
        row[j] = 0.f;
      } else {
        row[j] = silu_scalar(row[j]) * inv_len;
      }
    }
  }
}

// Conservative key range that still contains every keep_pair==true column.
void key_range(
    int i0,
    int br,
    int length,
    int max_attn_len,
    int contextual,
    int n_tgt,
    int* lo,
    int* hi) {
  const int prefix = std::min(i0 + br, length);
  *lo = 0;
  *hi = prefix;
  if (contextual > 0 || n_tgt > 0) {
    *hi = length;
    return;
  }
  if (max_attn_len > 0) {
    const int oldest = i0 - max_attn_len;
    if (oldest > 0) {
      *lo = oldest;
    }
  }
}

bool skip_ktile(
    int64_t i0,
    int br,
    int k0,
    int bc,
    int max_attn_len,
    int contextual,
    int n_tgt) {
  if (k0 > static_cast<int>(i0) + br - 1 && contextual <= 0) {
    return true;
  }
  if (max_attn_len > 0 && contextual <= 0 && n_tgt <= 0) {
    if (static_cast<int>(i0) > k0 + bc - 1 + max_attn_len) {
      return true;
    }
  }
  return false;
}

bool interior_tile(
    int64_t i0,
    int br,
    int k0,
    int bc,
    int max_attn_len,
    int contextual,
    int n_tgt) {
  if (contextual > 0 || n_tgt > 0) {
    return false;
  }
  if (k0 + bc - 1 > static_cast<int>(i0)) {
    return false;
  }
  if (max_attn_len > 0 && static_cast<int>(i0) + br - 1 - k0 > max_attn_len) {
    return false;
  }
  return true;
}

inline void pack_rows(
    float* dst,
    const float* src,
    int rows,
    int dim,
    int lda) {
  for (int r = 0; r < rows; ++r) {
    std::memcpy(dst + r * dim, src + r * lda, sizeof(float) * static_cast<size_t>(dim));
  }
}

int decode_tile(int64_t schedule) {
  switch ((schedule >> 16) & 0xff) {
    case 1:
      return 128;
    case 2:
      return 256;
    case 3:
      return kTileMax;
    default:
      return 64;
  }
}

struct Scratch {
  float* q;
  float* k;
  float* v;
  float* scores;
  float* acc;
  Scratch() {
    auto alloc = [](size_t n) -> float* {
      size_t bytes = n * sizeof(float);
      if (bytes % 64) {
        bytes += 64 - (bytes % 64);
      }
      return static_cast<float*>(std::aligned_alloc(64, bytes));
    };
    q = alloc(static_cast<size_t>(kTileMax) * kDMax);
    k = alloc(static_cast<size_t>(kTileMax) * kDMax);
    v = alloc(static_cast<size_t>(kTileMax) * kDMax);
    scores = alloc(static_cast<size_t>(kTileMax) * kTileMax);
    acc = alloc(static_cast<size_t>(kTileMax) * kDMax);
  }
  ~Scratch() {
    std::free(q);
    std::free(k);
    std::free(v);
    std::free(scores);
    std::free(acc);
  }
};

Scratch& scratch() {
  thread_local Scratch ws;
  return ws;
}

void one_tile(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int64_t seq_start,
    int64_t length,
    int64_t num_heads,
    int64_t head,
    int64_t out_heads,
    int64_t i0,
    int dim_qk,
    int dim_v,
    float alpha,
    float inv_len,
    int max_attn_len,
    int contextual,
    int n_tgt,
    int64_t schedule,
    int tile) {
  const int64_t kind = schedule & 0xff;
  const bool no_pack = (schedule & kFlagNoPack) != 0;
  const bool scalar_silu = (schedule & kFlagScalarSilu) != 0;
  const bool always_mask = (schedule & kFlagAlwaysMask) != 0;
  const int q_lda = static_cast<int>(num_heads * dim_qk);
  const int v_lda = static_cast<int>(num_heads * dim_v);
  const int o_lda = static_cast<int>(out_heads * dim_v);
  const float* qh = q + seq_start * q_lda + head * dim_qk;
  const float* kh = k + seq_start * q_lda + head * dim_qk;
  const float* vh = v + seq_start * v_lda + head * dim_v;
  float* oh = out + seq_start * o_lda + head * dim_v;
  const int br = static_cast<int>(std::min(i0 + static_cast<int64_t>(tile), length) - i0);
  if (g_profile) {
    TileProf& st = mine();
    const int full_hi = static_cast<int>(i0 + br);
    for (int k0 = 0; k0 < full_hi; k0 += tile) {
      const int bc = std::min(tile, full_hi - k0);
      const bool window = max_attn_len > 0 && contextual <= 0 && n_tgt <= 0 &&
          static_cast<int>(i0) > k0 + bc - 1 + max_attn_len;
      if (window) {
        if (kind == kSchedSkip) {
          st.skip_window += 1;
        } else {
          st.window_zeroed += 1;
        }
      } else {
        st.keep += 1;
      }
    }
  }
  int k_lo = 0;
  int k_hi = static_cast<int>(i0 + br);
  if (kind == kSchedSkip) {
    key_range(
        static_cast<int>(i0),
        br,
        static_cast<int>(length),
        max_attn_len,
        contextual,
        n_tgt,
        &k_lo,
        &k_hi);
  }
  if (k_lo >= k_hi) {
    for (int r = 0; r < br; ++r) {
      std::memset(oh + (i0 + r) * o_lda, 0, sizeof(float) * static_cast<size_t>(dim_v));
    }
    return;
  }

  Scratch& ws = scratch();
  float* q_pack = ws.q;
  float* k_pack = ws.k;
  float* v_pack = ws.v;
  float* scores = ws.scores;
  float* acc = ws.acc;
  std::memset(acc, 0, sizeof(float) * static_cast<size_t>(br * dim_v));
  const int64_t t_pack0 = g_profile ? now_ns() : 0;
  if (!no_pack) {
    pack_rows(q_pack, qh + i0 * q_lda, br, dim_qk, q_lda);
  }
  if (g_profile) {
    mine().ns_pack += now_ns() - t_pack0;
  }

  for (int k0 = k_lo; k0 < k_hi; k0 += tile) {
    const int bc = std::min(tile, k_hi - k0);
    if (kind == kSchedSkip &&
        skip_ktile(i0, br, k0, bc, max_attn_len, contextual, n_tgt)) {
      continue;
    }
    if (kind == kSchedDense && k0 > static_cast<int>(i0) + br - 1 && contextual <= 0) {
      continue;
    }
    const int64_t t0 = g_profile ? now_ns() : 0;
    if (!no_pack) {
      pack_rows(k_pack, kh + k0 * q_lda, bc, dim_qk, q_lda);
      pack_rows(v_pack, vh + k0 * v_lda, bc, dim_v, v_lda);
    }
    if (g_profile) {
      mine().ns_pack += now_ns() - t0;
    }
    const int64_t t1 = g_profile ? now_ns() : 0;
    if (no_pack) {
      cblas_sgemm(
          CblasRowMajor,
          CblasNoTrans,
          CblasTrans,
          br,
          bc,
          dim_qk,
          alpha,
          qh + i0 * q_lda,
          q_lda,
          kh + k0 * q_lda,
          q_lda,
          0.f,
          scores,
          tile);
    } else {
      cblas_sgemm(
          CblasRowMajor,
          CblasNoTrans,
          CblasTrans,
          br,
          bc,
          dim_qk,
          alpha,
          q_pack,
          dim_qk,
          k_pack,
          dim_qk,
          0.f,
          scores,
          tile);
    }
    if (g_profile) {
      mine().ns_qk += now_ns() - t1;
    }
    const int64_t t2 = g_profile ? now_ns() : 0;
    if (!always_mask && interior_tile(i0, br, k0, bc, max_attn_len, contextual, n_tgt)) {
      if (scalar_silu) {
        silu_scale_scalar(scores, br, bc, tile, inv_len);
      } else {
        silu_scale(scores, br, bc, tile, inv_len);
      }
    } else {
      apply_silu_mask(
          scores,
          br,
          bc,
          tile,
          i0,
          k0,
          static_cast<int>(length),
          inv_len,
          max_attn_len,
          contextual,
          n_tgt,
          scalar_silu);
    }
    if (g_profile) {
      mine().ns_silu += now_ns() - t2;
    }
    const int64_t t3 = g_profile ? now_ns() : 0;
    if (no_pack) {
      cblas_sgemm(
          CblasRowMajor,
          CblasNoTrans,
          CblasNoTrans,
          br,
          dim_v,
          bc,
          1.f,
          scores,
          tile,
          vh + k0 * v_lda,
          v_lda,
          1.f,
          acc,
          dim_v);
    } else {
      cblas_sgemm(
          CblasRowMajor,
          CblasNoTrans,
          CblasNoTrans,
          br,
          dim_v,
          bc,
          1.f,
          scores,
          tile,
          v_pack,
          dim_v,
          1.f,
          acc,
          dim_v);
    }
    if (g_profile) {
      mine().ns_av += now_ns() - t3;
    }
  }
  for (int r = 0; r < br; ++r) {
    std::memcpy(oh + (i0 + r) * o_lda, acc + r * dim_v, sizeof(float) * static_cast<size_t>(dim_v));
  }
}

}  // namespace

extern "C" {

int hstu_tiled_attn_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    const int64_t* offsets,
    int64_t batch,
    int64_t num_heads,
    int64_t dim_qk,
    int64_t dim_v,
    float alpha,
    int64_t max_seq_len,
    int64_t max_attn_len,
    int64_t contextual_seq_len,
    const int64_t* num_targets,
    int64_t schedule) {
  if (!q || !k || !v || !out || !offsets || batch <= 0 || num_heads <= 0) {
    return 1;
  }
  if (dim_qk <= 0 || dim_v <= 0 || dim_qk > kDMax || dim_v > kDMax || max_seq_len <= 0) {
    return 2;
  }
  if ((schedule & 0xff) != kSchedSkip && (schedule & 0xff) != kSchedDense) {
    return 3;
  }
  const int tile = decode_tile(schedule);
  const float inv_len = 1.f / static_cast<float>(max_seq_len);
  int64_t max_len = 0;
  for (int64_t b = 0; b < batch; ++b) {
    max_len = std::max(max_len, offsets[b + 1] - offsets[b]);
  }
  const int64_t ntiles = (max_len + tile - 1) / tile;

  if ((schedule & kFlagPackOnce) != 0) {
    struct HeadPack {
      std::vector<float> q;
      std::vector<float> k;
      std::vector<float> v;
    };
    std::vector<HeadPack> packs(static_cast<size_t>(batch * num_heads));
    const int q_lda0 = static_cast<int>(num_heads * dim_qk);
    const int v_lda0 = static_cast<int>(num_heads * dim_v);
    for (int64_t b = 0; b < batch; ++b) {
      const int64_t start = offsets[b];
      const int length = static_cast<int>(offsets[b + 1] - start);
      for (int64_t h = 0; h < num_heads; ++h) {
        HeadPack& hp = packs[static_cast<size_t>(b * num_heads + h)];
        hp.q.resize(static_cast<size_t>(length) * static_cast<size_t>(dim_qk));
        hp.k.resize(static_cast<size_t>(length) * static_cast<size_t>(dim_qk));
        hp.v.resize(static_cast<size_t>(length) * static_cast<size_t>(dim_v));
      }
    }
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h = 0; h < num_heads; ++h) {
        const int64_t start = offsets[b];
        const int length = static_cast<int>(offsets[b + 1] - start);
        HeadPack& hp = packs[static_cast<size_t>(b * num_heads + h)];
        const int64_t tpack = g_profile ? now_ns() : 0;
        pack_rows(
            hp.q.data(), q + start * q_lda0 + h * dim_qk, length, static_cast<int>(dim_qk), q_lda0);
        pack_rows(
            hp.k.data(), k + start * q_lda0 + h * dim_qk, length, static_cast<int>(dim_qk), q_lda0);
        pack_rows(
            hp.v.data(), v + start * v_lda0 + h * dim_v, length, static_cast<int>(dim_v), v_lda0);
        if (g_profile) {
          mine().ns_pack += now_ns() - tpack;
        }
      }
    }
    const int64_t packed_sched = schedule | kFlagNoPack;
#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(dynamic)
#endif
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h = 0; h < num_heads; ++h) {
        for (int64_t t = 0; t < ntiles; ++t) {
          const int64_t start = offsets[b];
          const int64_t length = offsets[b + 1] - start;
          const int64_t i0 = t * tile;
          if (i0 >= length) {
            continue;
          }
          HeadPack& hp = packs[static_cast<size_t>(b * num_heads + h)];
          float* oh = out + start * v_lda0 + h * dim_v;
          const int n_tgt = (num_targets == nullptr) ? 0 : static_cast<int>(num_targets[b]);
          one_tile(
              hp.q.data(),
              hp.k.data(),
              hp.v.data(),
              oh,
              0,
              length,
              1,
              0,
              num_heads,
              i0,
              static_cast<int>(dim_qk),
              static_cast<int>(dim_v),
              alpha,
              inv_len,
              static_cast<int>(max_attn_len),
              static_cast<int>(contextual_seq_len),
              n_tgt,
              packed_sched,
              tile);
        }
      }
    }
    return 0;
  }

#ifdef _OPENMP
#pragma omp parallel for collapse(3) schedule(dynamic)
#endif
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t h = 0; h < num_heads; ++h) {
      for (int64_t t = 0; t < ntiles; ++t) {
        const int64_t start = offsets[b];
        const int64_t length = offsets[b + 1] - start;
        const int64_t i0 = t * tile;
        if (i0 >= length) {
          continue;
        }
        const int n_tgt = (num_targets == nullptr) ? 0 : static_cast<int>(num_targets[b]);
        one_tile(
            q,
            k,
            v,
            out,
            start,
            length,
            num_heads,
            h,
            num_heads,
            i0,
            static_cast<int>(dim_qk),
            static_cast<int>(dim_v),
            alpha,
            inv_len,
            static_cast<int>(max_attn_len),
            static_cast<int>(contextual_seq_len),
            n_tgt,
            schedule,
            tile);
      }
    }
  }
  return 0;
}

const char* hstu_tiled_attn_isa(void) {
#if defined(HSTU_AVX512)
  return "avx512-pack+mkl";
#elif defined(HSTU_AVX2)
  return "avx2-pack+mkl";
#else
  return "pack+mkl";
#endif
}

int hstu_score_op_f32(
    float* x,
    int64_t rows,
    int64_t cols,
    int64_t ldc,
    float inv,
    int64_t op,
    int64_t repeats) {
  if (!x || rows <= 0 || cols <= 0 || ldc < cols || repeats <= 0) {
    return 1;
  }
  const int br = static_cast<int>(rows);
  const int bc = static_cast<int>(cols);
  const int ld = static_cast<int>(ldc);
  for (int64_t r = 0; r < repeats; ++r) {
    if (op == 0) {
      silu_scale(x, br, bc, ld, inv);
    } else if (op == 1) {
      silu_scale_scalar(x, br, bc, ld, inv);
    } else if (op == 2) {
      softmax_rows(x, br, bc, ld);
    } else {
      return 2;
    }
  }
  return 0;
}

void hstu_attn_stats_reset(int64_t profile) {
  g_profile = profile ? 1 : 0;
  std::memset(g_thr, 0, sizeof(g_thr));
}

void hstu_attn_stats_read(int64_t* out8) {
  if (!out8) {
    return;
  }
  TileProf sum{};
  int n = 1;
#ifdef _OPENMP
  n = omp_get_max_threads();
#endif
  if (n > kMaxThreads) {
    n = kMaxThreads;
  }
  for (int i = 0; i < n; ++i) {
    sum.keep += g_thr[i].keep;
    sum.window_zeroed += g_thr[i].window_zeroed;
    sum.skip_window += g_thr[i].skip_window;
    sum.skip_future += g_thr[i].skip_future;
    sum.ns_pack += g_thr[i].ns_pack;
    sum.ns_qk += g_thr[i].ns_qk;
    sum.ns_silu += g_thr[i].ns_silu;
    sum.ns_av += g_thr[i].ns_av;
  }
  out8[0] = sum.keep;
  out8[1] = sum.window_zeroed;
  out8[2] = sum.skip_window;
  out8[3] = sum.skip_future;
  out8[4] = sum.ns_pack;
  out8[5] = sum.ns_qk;
  out8[6] = sum.ns_silu;
  out8[7] = sum.ns_av;
}

}  // extern "C"
