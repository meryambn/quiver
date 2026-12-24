// Distance kernels. AVX2+FMA when the compiler targets it, portable scalar loop otherwise.
#pragma once

#include <cmath>
#include <cstddef>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define QUIVER_AVX2 1
#endif

namespace quiver {

#ifdef QUIVER_AVX2
inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 sh = _mm_movehdup_ps(lo);
  __m128 s = _mm_add_ps(lo, sh);
  sh = _mm_movehl_ps(sh, s);
  s = _mm_add_ss(s, sh);
  return _mm_cvtss_f32(s);
}
#endif

/// Squared Euclidean distance.
inline float l2sq(const float* a, const float* b, std::size_t d) {
  std::size_t i = 0;
  float r = 0.f;
#ifdef QUIVER_AVX2
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (; i + 16 <= d; i += 16) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
  }
  for (; i + 8 <= d; i += 8) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
  }
  r = hsum256(_mm256_add_ps(s0, s1));
#endif
  for (; i < d; ++i) {
    float t = a[i] - b[i];
    r += t * t;
  }
  return r;
}

/// Inner product.
inline float dot(const float* a, const float* b, std::size_t d) {
  std::size_t i = 0;
  float r = 0.f;
#ifdef QUIVER_AVX2
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (; i + 16 <= d; i += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
  }
  for (; i + 8 <= d; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  r = hsum256(_mm256_add_ps(s0, s1));
#endif
  for (; i < d; ++i) r += a[i] * b[i];
  return r;
}

inline void normalize(float* v, std::size_t d) {
  float n = std::sqrt(dot(v, v, d));
  if (n > 0.f)
    for (std::size_t i = 0; i < d; ++i) v[i] /= n;
}

enum class Metric : int { L2 = 0, Cosine = 1, IP = 2 };

/// Smaller is closer for every metric (cosine/IP are turned into 1 - <a,b> and -<a,b>).
inline float distance(Metric m, const float* a, const float* b, std::size_t d) {
  switch (m) {
    case Metric::L2: return l2sq(a, b, d);
    case Metric::Cosine: return 1.f - dot(a, b, d);
    default: return -dot(a, b, d);
  }
}

}  // namespace quiver
