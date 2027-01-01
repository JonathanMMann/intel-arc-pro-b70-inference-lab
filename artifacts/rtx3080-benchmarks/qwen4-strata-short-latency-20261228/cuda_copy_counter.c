/* Diagnostic interposer: count successful CUDA runtime copy submissions.
 * No engine/kernel changes, GPU allocations, extra threads or copy changes.
 * Graph replay and copies through other APIs are absent: these are lower bounds.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

struct Counters {
    uint64_t magic, version, pid;
    _Atomic uint64_t bytes[5];
    _Atomic uint64_t calls[5];
    _Atomic uint64_t failures;
    /* Backward-compatible extension after the original fourteen uint64 fields. */
    uint64_t size_magic;
    _Atomic uint64_t h2d_bin_bytes[8];
    _Atomic uint64_t h2d_bin_calls[8];
};
_Static_assert(offsetof(struct Counters, size_magic) == 112, "Keep the original counter ABI unchanged");
static struct Counters *counts;
static pthread_once_t async_once = PTHREAD_ONCE_INIT;
static pthread_once_t sync_once = PTHREAD_ONCE_INIT;
static pthread_once_t ptsz_once = PTHREAD_ONCE_INIT;
static pthread_once_t ptds_once = PTHREAD_ONCE_INIT;
static int (*real_async)(void *, const void *, size_t, int, void *);
static int (*real_sync)(void *, const void *, size_t, int);
static int (*real_ptsz)(void *, const void *, size_t, int, void *);
static int (*real_ptds)(void *, const void *, size_t, int);
static _Thread_local int nesting;

__attribute__((constructor)) static void init_counter(void) {
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n < 0) return;
    exe[n] = 0;
    const char *base = strrchr(exe, '/');
    if (strcmp(base ? base + 1 : exe, "strata") != 0) return;
    const char *path = getenv("STRATA_COPY_COUNTER_FILE");
    if (!path || strncmp(path, "/data/state/strata/", 19) != 0) return;
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return;
    if (ftruncate(fd, 4096) != 0) { close(fd); return; }
    void *p = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return;
    counts = p;
    memset(counts, 0, sizeof(*counts));
    counts->version = 1;
    counts->pid = (uint64_t) getpid();
    counts->size_magic = UINT64_C(0x535A484953543031);
    counts->magic = UINT64_C(0x5354524154414350);
}

static void resolve_async(void) { *(void **) (&real_async) = dlsym(RTLD_NEXT, "cudaMemcpyAsync"); }
static void resolve_sync(void) { *(void **) (&real_sync) = dlsym(RTLD_NEXT, "cudaMemcpy"); }
static void resolve_ptsz(void) { *(void **) (&real_ptsz) = dlsym(RTLD_NEXT, "cudaMemcpyAsync_ptsz"); }
static void resolve_ptds(void) { *(void **) (&real_ptds) = dlsym(RTLD_NEXT, "cudaMemcpy_ptds"); }
static void add(size_t bytes, int kind, int result) {
    if (!counts) return;
    if (result != 0) { atomic_fetch_add_explicit(&counts->failures, 1, memory_order_relaxed); return; }
    if (kind < 0 || kind > 4) return;
    atomic_fetch_add_explicit(&counts->bytes[kind], bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&counts->calls[kind], 1, memory_order_relaxed);
    if (kind == 1) {
        static const size_t bounds[7] = {65536, 262144, 1048576, 2097152, 4194304, 16777216, 67108864};
        unsigned bin = 0;
        while (bin < 7 && bytes >= bounds[bin]) ++bin;
        atomic_fetch_add_explicit(&counts->h2d_bin_bytes[bin], bytes, memory_order_relaxed);
        atomic_fetch_add_explicit(&counts->h2d_bin_calls[bin], 1, memory_order_relaxed);
    }
}

int cudaMemcpyAsync(void *dst, const void *src, size_t bytes, int kind, void *stream) {
    pthread_once(&async_once, resolve_async);
    if (!real_async) return 999;
    int outer = nesting++ == 0;
    int result = real_async(dst, src, bytes, kind, stream);
    --nesting;
    if (outer) add(bytes, kind, result);
    return result;
}

int cudaMemcpy(void *dst, const void *src, size_t bytes, int kind) {
    pthread_once(&sync_once, resolve_sync);
    if (!real_sync) return 999;
    int outer = nesting++ == 0;
    int result = real_sync(dst, src, bytes, kind);
    --nesting;
    if (outer) add(bytes, kind, result);
    return result;
}

int cudaMemcpyAsync_ptsz(void *dst, const void *src, size_t bytes, int kind, void *stream) {
    pthread_once(&ptsz_once, resolve_ptsz);
    if (!real_ptsz) return 999;
    int outer = nesting++ == 0;
    int result = real_ptsz(dst, src, bytes, kind, stream);
    --nesting;
    if (outer) add(bytes, kind, result);
    return result;
}

int cudaMemcpy_ptds(void *dst, const void *src, size_t bytes, int kind) {
    pthread_once(&ptds_once, resolve_ptds);
    if (!real_ptds) return 999;
    int outer = nesting++ == 0;
    int result = real_ptds(dst, src, bytes, kind);
    --nesting;
    if (outer) add(bytes, kind, result);
    return result;
}
