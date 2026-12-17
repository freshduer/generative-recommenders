// Host-side copies that feed DMA.
//
// A PCIe DMA read of a line that is still Modified in some core's L2 needs a
// snoop per line; on SPR that makes H2D of a freshly written pinned buffer
// ~4x slower than H2D of the same bytes from DRAM. Streaming (non-temporal)
// stores write around the caches so the copy engine reads clean DRAM.

#include <immintrin.h>
#include <omp.h>

#include <cstdint>
#include <cstring>

namespace {

inline void copy_row_nt(char* dst, const char* src, int64_t bytes) {
  int64_t i = 0;
#if defined(__AVX512F__)
  for (; i + 64 <= bytes; i += 64) {
    __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
    _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
  }
#elif defined(__AVX2__)
  for (; i + 32 <= bytes; i += 32) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
  }
#endif
  if (i < bytes) std::memcpy(dst + i, src + i, bytes - i);
}

inline void copy_row(char* dst, const char* src, int64_t bytes) {
  std::memcpy(dst, src, bytes);
}

}  // namespace

extern "C" {

// out[r] = table[ids[r]] for r < n. Rows are row_bytes wide.
// nt != 0 uses streaming stores (dst rows must be 64B aligned).
int host_gather_rows(const void* table, const int64_t* ids, int64_t n, int64_t row_bytes, void* out,
                     int nt, int threads) {
  const char* base = static_cast<const char*>(table);
  char* dst = static_cast<char*>(out);
  if (nt && ((reinterpret_cast<uintptr_t>(out) & 63) || (row_bytes & 63))) return -1;
  constexpr int kAhead = 8;
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t r = 0; r < n; ++r) {
    if (r + kAhead < n) {
      const char* p = base + ids[r + kAhead] * row_bytes;
      for (int64_t off = 0; off < row_bytes; off += 64) _mm_prefetch(p + off, _MM_HINT_T0);
    }
    const char* src = base + ids[r] * row_bytes;
    if (nt)
      copy_row_nt(dst + r * row_bytes, src, row_bytes);
    else
      copy_row(dst + r * row_bytes, src, row_bytes);
  }
  if (nt) _mm_sfence();
  return 0;
}

// Plain or streaming bulk copy, split across threads in 4 KiB-aligned chunks.
int host_copy(void* dst, const void* src, int64_t bytes, int nt, int threads) {
  char* d = static_cast<char*>(dst);
  const char* s = static_cast<const char*>(src);
  if (nt && (reinterpret_cast<uintptr_t>(dst) & 63)) return -1;
  const int64_t chunk = 1 << 16;
  const int64_t chunks = (bytes + chunk - 1) / chunk;
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t c = 0; c < chunks; ++c) {
    int64_t lo = c * chunk;
    int64_t len = (lo + chunk <= bytes) ? chunk : bytes - lo;
    if (nt)
      copy_row_nt(d + lo, s + lo, len);
    else
      std::memcpy(d + lo, s + lo, len);
  }
  if (nt) _mm_sfence();
  return 0;
}

// Write back and evict [ptr, ptr+bytes) from every cache level.
void host_flush(const void* ptr, int64_t bytes) {
  const char* p = static_cast<const char*>(ptr);
  for (int64_t off = 0; off < bytes; off += 64) {
#if defined(__CLFLUSHOPT__)
    __builtin_ia32_clflushopt(p + off);
#else
    _mm_clflush(p + off);
#endif
  }
  _mm_sfence();
}

}  // extern "C"
