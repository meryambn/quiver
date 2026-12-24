/* C ABI for quiver, used by the Python (ctypes) binding. All functions return 0 / a count on
 * success; on error they return -1 (or 0 for pointers) and quiver_last_error() explains why. */
#ifndef QUIVER_C_H
#define QUIVER_C_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#define QUIVER_API __declspec(dllexport)
#else
#define QUIVER_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct quiver_index quiver_index;

/* metric: 0 = L2, 1 = cosine, 2 = inner product. policy: 0 = tombstone, 1 = tombstone-avoid, 2 = reuse */
QUIVER_API quiver_index* quiver_create(int dim, size_t capacity, int metric, int M, int ef_construction,
                                       uint64_t seed, int policy);
QUIVER_API void quiver_free(quiver_index* idx);
QUIVER_API int quiver_add(quiver_index* idx, const float* data, const uint64_t* labels, size_t n, int threads);
QUIVER_API int quiver_mark_deleted(quiver_index* idx, uint64_t label);
QUIVER_API long long quiver_consolidate(quiver_index* idx, int threads);
QUIVER_API int quiver_reserve(quiver_index* idx, size_t capacity);
/* Writes nq*k labels (UINT64_MAX where fewer than k results) and distances. */
QUIVER_API int quiver_search(const quiver_index* idx, const float* queries, size_t nq, size_t k, size_t ef,
                             uint64_t* labels_out, float* dist_out, int threads);
QUIVER_API size_t quiver_size(const quiver_index* idx);
QUIVER_API size_t quiver_slots_used(const quiver_index* idx);
QUIVER_API size_t quiver_tombstones(const quiver_index* idx);
QUIVER_API size_t quiver_capacity(const quiver_index* idx);
QUIVER_API size_t quiver_memory_bytes(const quiver_index* idx);
QUIVER_API const char* quiver_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
