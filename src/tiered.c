// This file is a part of Julia. License is MIT: https://julialang.org/license

// Tiered compilation runtime.
//
// Implements the one-shot enqueue CAS protocol, a bounded FIFO queue,
// the worker-pop entry point, the writer-side promotion swap, and the
// codegen prologue hook (`jl_tier_enqueue_mi`).
// See contrib/tiered_compilation_plan.md.
//
// Threading note: `jl_tier_enqueue` may be called concurrently from any
// thread, including from JIT'd code with no Julia frame on the stack.
// It must never allocate Julia-managed memory, never take a Julia
// GC-managed lock, and must guarantee that for any given `ci` at most
// one call observes the "first-to-set" outcome — the entire promotion
// pipeline downstream relies on this single-writer invariant.
//
// GC rooting: the queue holds raw `jl_code_instance_t *` without
// adding a GC root. CodeInstances reach the queue only after their MI
// is reachable from the method table, and stay reachable through
// `mi->cache` until popped and processed. If/when we promote and free
// the displaced T0 instance we must add explicit rooting; for now,
// CIs are not freed.

#include "julia.h"
#include "julia_internal.h"
#include "julia_atomics.h"
#include "support/arraylist.h"
#include "uv.h"

#ifdef __cplusplus
extern "C" {
#endif

// Logging control. 0 = silent (default), 1 = log every first-time enqueue.
// Toggled via the `JULIA_TIER_DEBUG` env var at startup, or by the test
// helper `jl_tier_set_debug`. Plain int — racy reads are acceptable for a
// debug toggle.
static int tier_debug = -1;

static int tier_debug_enabled(void) JL_NOTSAFEPOINT
{
    int d = tier_debug;
    if (__builtin_expect(d < 0, 0)) {
        const char *env = getenv("JULIA_TIER_DEBUG");
        d = (env && env[0] && env[0] != '0') ? 1 : 0;
        tier_debug = d;
    }
    return d;
}

JL_DLLEXPORT void jl_tier_set_debug(int enabled) JL_NOTSAFEPOINT
{
    tier_debug = enabled ? 1 : 0;
}

// Statistics for tests. Atomic counters, no synchronization with anything
// else. Read with `jl_tier_get_stats`.
static _Atomic(uint64_t) tier_enqueue_calls = 0;
static _Atomic(uint64_t) tier_enqueue_wins = 0;
static _Atomic(uint64_t) tier_queue_pushes = 0;
static _Atomic(uint64_t) tier_queue_pops = 0;
static _Atomic(uint64_t) tier_queue_drops = 0; // enqueue arrived before init
static _Atomic(uint64_t) tier_swaps = 0;       // successful jl_tier_promote_swap

JL_DLLEXPORT uint64_t jl_tier_get_swaps(void) JL_NOTSAFEPOINT
{
    return jl_atomic_load_relaxed(&tier_swaps);
}

// Per-thread optimization level override consulted by jl_get_module_optlevel.
// -1 = no override (default). Set by the tier worker to 3 around T1 codegen
// so re-compiled functions are optimized at -O3 regardless of the module's
// declared optlevel.
static __thread int tier_optlevel_override = -1;

JL_DLLEXPORT int jl_tier_get_optlevel_override(void) JL_NOTSAFEPOINT
{
    return tier_optlevel_override;
}

JL_DLLEXPORT void jl_tier_set_optlevel_override(int lvl) JL_NOTSAFEPOINT
{
    tier_optlevel_override = lvl;
}

// Global baseline optlevel for T0 (first-time) codegen. Default 0 (T0 emits
// at -O0, the cheapest LLVM pipeline). Override with the env
// var `JULIA_TIER_T0_OPTLEVEL=0..3`; set to a negative value to disable
// the override entirely (modules keep their own optlevel). The per-thread
// override above takes precedence so the tier worker can still emit -O3.
static _Atomic(int) tier_t0_optlevel = -2; // -2 = uninitialized sentinel

JL_DLLEXPORT int jl_tier_get_t0_optlevel(void) JL_NOTSAFEPOINT
{
    int v = jl_atomic_load_relaxed(&tier_t0_optlevel);
    if (__builtin_expect(v == -2, 0)) {
        const char *env = getenv("JULIA_TIER_T0_OPTLEVEL");
        int parsed = 0; // default: T0 = -O0
        if (env && env[0]) {
            if (env[0] == '-' && env[1] >= '0' && env[1] <= '9' && env[2] == '\0')
                parsed = -1; // any negative disables the override
            else if (env[0] >= '0' && env[0] <= '3' && env[1] == '\0')
                parsed = env[0] - '0';
        }
        jl_atomic_store_relaxed(&tier_t0_optlevel, parsed);
        return parsed;
    }
    return v;
}

JL_DLLEXPORT void jl_tier_set_t0_optlevel(int lvl) JL_NOTSAFEPOINT
{
    jl_atomic_store_relaxed(&tier_t0_optlevel, lvl);
}

// T0 = interpreter switch. When set, `jl_mi_cache_insert` installs
// `jl_fptr_interpret_call` on freshly-inferred CIs (skipped on the tier
// worker thread). With invoke set and specptr=NULL, callers' codegen
// emits indirect jl_invoke and no native code is ever JITted for these
// CIs. The interpreter prologue probes via `jl_tier_enqueue_mi`, so the
// worker still promotes hot CIs to native -O3. Toggle via env var
// `JULIA_TIER_T0_INTERPRET=1`.
static _Atomic(int) tier_t0_interpret = -1; // -1 = uninitialized

JL_DLLEXPORT int jl_tier_t0_interpret_enabled(void) JL_NOTSAFEPOINT
{
    int v = jl_atomic_load_relaxed(&tier_t0_interpret);
    if (__builtin_expect(v < 0, 0)) {
        const char *env = getenv("JULIA_TIER_T0_INTERPRET");
        v = (env && env[0] && env[0] != '0') ? 1 : 0;
        jl_atomic_store_relaxed(&tier_t0_interpret, v);
    }
    return v;
}

JL_DLLEXPORT void jl_tier_set_t0_interpret(int enabled) JL_NOTSAFEPOINT
{
    jl_atomic_store_relaxed(&tier_t0_interpret, enabled ? 1 : 0);
}

// Hotness threshold. T0 functions call `jl_tier_enqueue_mi` on
// every entry; the CI is only pushed onto the promotion queue after its
// per-CI call count reaches this threshold. Default 10. Tune via the
// `JULIA_TIER_THRESHOLD` env var or `jl_tier_set_threshold`.
static _Atomic(uint32_t) tier_threshold = 0; // 0 = uninitialized sentinel

JL_DLLEXPORT uint32_t jl_tier_get_threshold(void) JL_NOTSAFEPOINT
{
    uint32_t t = jl_atomic_load_relaxed(&tier_threshold);
    if (__builtin_expect(t == 0, 0)) {
        const char *env = getenv("JULIA_TIER_THRESHOLD");
        long parsed = env ? strtol(env, NULL, 10) : 10; // default threshold
        if (parsed < 1) parsed = 1;
        if (parsed > 0x7fffffff) parsed = 0x7fffffff;
        t = (uint32_t)parsed;
        jl_atomic_store_relaxed(&tier_threshold, t);
    }
    return t;
}

JL_DLLEXPORT void jl_tier_set_threshold(uint32_t n) JL_NOTSAFEPOINT
{
    if (n < 1) n = 1;
    jl_atomic_store_relaxed(&tier_threshold, n);
}

// Per-CI call-count side table. Fixed-size open-addressed hash (no
// allocation), one entry per bucket; collisions evict the older entry
// (the evicted CI just restarts its count from 1 — conservative but
// keeps the table O(1) and lock-free-ish). Protected by a dedicated
// mutex so the queue mutex is not held on the per-call hot path.
#define TIER_COUNT_BUCKETS 4096
static uv_mutex_t tier_count_mutex;
static struct {
    jl_code_instance_t *ci;
    uint32_t count;
} tier_counts[TIER_COUNT_BUCKETS];

// Returns the post-increment count for `ci`. On collision overwrites the
// existing slot and returns 1.
static uint32_t tier_bump_count(jl_code_instance_t *ci) JL_NOTSAFEPOINT
{
    uint32_t h = (uint32_t)(((uintptr_t)ci >> 4) ^ ((uintptr_t)ci >> 16))
                 & (TIER_COUNT_BUCKETS - 1);
    uv_mutex_lock(&tier_count_mutex);
    uint32_t c;
    if (tier_counts[h].ci == ci) {
        c = ++tier_counts[h].count;
    } else {
        tier_counts[h].ci = ci;
        tier_counts[h].count = 1;
        c = 1;
    }
    uv_mutex_unlock(&tier_count_mutex);
    return c;
}

JL_DLLEXPORT void jl_tier_get_stats(uint64_t *calls, uint64_t *wins) JL_NOTSAFEPOINT
{
    if (calls) *calls = jl_atomic_load_relaxed(&tier_enqueue_calls);
    if (wins)  *wins  = jl_atomic_load_relaxed(&tier_enqueue_wins);
}

JL_DLLEXPORT void jl_tier_get_queue_stats(uint64_t *pushes, uint64_t *pops, uint64_t *drops) JL_NOTSAFEPOINT
{
    if (pushes) *pushes = jl_atomic_load_relaxed(&tier_queue_pushes);
    if (pops)   *pops   = jl_atomic_load_relaxed(&tier_queue_pops);
    if (drops)  *drops  = jl_atomic_load_relaxed(&tier_queue_drops);
}

JL_DLLEXPORT void jl_tier_reset_stats(void) JL_NOTSAFEPOINT
{
    jl_atomic_store_relaxed(&tier_enqueue_calls, 0);
    jl_atomic_store_relaxed(&tier_enqueue_wins, 0);
    jl_atomic_store_relaxed(&tier_queue_pushes, 0);
    jl_atomic_store_relaxed(&tier_queue_pops, 0);
    jl_atomic_store_relaxed(&tier_queue_drops, 0);
    jl_atomic_store_relaxed(&tier_swaps, 0);
}

// Queue protected by a raw uv_mutex (NOT a Julia lock) so it can be taken
// from JIT-emitted code without any Julia frame on the stack.
// `tier_initialized` is set last during init with a release store; readers
// load it with acquire and only then touch the mutex/queue.
static _Atomic(int) tier_initialized = 0;
static uv_mutex_t tier_queue_mutex;
static arraylist_t tier_queue;
static uv_async_t *tier_wakeup = NULL; // optional: NULL means no async wake

// Initialize the queue. Idempotent. Called once from `julia_init` before any
// jl_tier_enqueue can win (codegen wiring is in 3d), but we don't rely on
// that — `jl_tier_enqueue` checks `tier_initialized` and drops otherwise.
JL_DLLEXPORT void jl_tier_init(void) JL_NOTSAFEPOINT
{
    if (jl_atomic_load_acquire(&tier_initialized))
        return;
    uv_mutex_init(&tier_queue_mutex);
    uv_mutex_init(&tier_count_mutex);
    arraylist_new(&tier_queue, 64);
    jl_atomic_store_release(&tier_initialized, 1);
}

// Register an optional uv_async handle that gets `uv_async_send` on every
// successful push. Caller (Julia worker task) owns the handle's lifetime
// and must clear it (pass NULL) before destroying it.
JL_DLLEXPORT void jl_tier_set_wakeup(uv_async_t *async) JL_NOTSAFEPOINT
{
    tier_wakeup = async;
}

// Pop one CI. Returns NULL if empty or not initialized.
// Called from the worker task at a normal Julia safepoint.
JL_DLLEXPORT jl_code_instance_t *jl_tier_worker_pop(void) JL_NOTSAFEPOINT
{
    if (!jl_atomic_load_acquire(&tier_initialized))
        return NULL;
    jl_code_instance_t *ci = NULL;
    uv_mutex_lock(&tier_queue_mutex);
    if (tier_queue.len > 0)
        ci = (jl_code_instance_t*)arraylist_pop(&tier_queue);
    uv_mutex_unlock(&tier_queue_mutex);
    if (ci != NULL)
        jl_atomic_fetch_add_relaxed(&tier_queue_pops, 1);
    return ci;
}

// Synchronously drain the tier queue on the calling thread. Used by the
// AOT save path (pkgimage / sysimage) so any in-flight T1 promotion lands
// before the artifact is written: hot CIs end up with their optimized
// specptr baked into the pkgimage instead of the unoptimized T0 code.
//
// Must be called from a normal Julia task — `jl_tier_compile_and_swap`
// runs full codegen and may take internal Julia locks. We deliberately do
// NOT wait for the asynchronous worker task here; instead we steal its
// work, which guarantees forward progress even if the worker is busy on
// an unrelated CI or has not been scheduled yet.
JL_DLLEXPORT void jl_tier_drain(void)
{
    if (!jl_atomic_load_acquire(&tier_initialized))
        return;
    uint64_t promoted = 0, failed = 0;
    while (1) {
        jl_code_instance_t *ci = jl_tier_worker_pop();
        if (ci == NULL)
            break;
        if (jl_tier_compile_and_swap(ci)) {
            promoted++;
        }
        else {
            jl_tier_mark_optimized(ci);
            failed++;
        }
    }
    if (tier_debug_enabled()) {
        jl_safe_printf("[tier] drain: %llu promoted, %llu skipped "
                       "(calls=%llu wins=%llu pushes=%llu pops=%llu drops=%llu)\n",
                       (unsigned long long)promoted, (unsigned long long)failed,
                       (unsigned long long)jl_atomic_load_relaxed(&tier_enqueue_calls),
                       (unsigned long long)jl_atomic_load_relaxed(&tier_enqueue_wins),
                       (unsigned long long)jl_atomic_load_relaxed(&tier_queue_pushes),
                       (unsigned long long)jl_atomic_load_relaxed(&tier_queue_pops),
                       (unsigned long long)jl_atomic_load_relaxed(&tier_queue_drops));
    }
}

// Atomically install (new_invoke, new_specptr) on `ci` and mark it
// OPTIMIZED. Implements the writer protocol from the tiered compilation
// plan; safe vs. concurrent `jl_read_codeinst_invoke` readers.
//
// Preconditions: the caller must have won the PROMOTING CAS for `ci` via
// `jl_tier_enqueue`. Returns 1 on success, 0 if `ci` is NULL, the inputs
// are invalid, the PROMOTING bit isn't set, or OPTIMIZED is already set.
//
// Sequence (matches contrib/tiered_compilation_plan.md):
//   1. Clear MATCHES (forces concurrent readers into the retry loop)
//   2. Publish new specptr (relaxed)
//   3. Publish new invoke (release) — linearization point for readers
//   4. Re-set MATCHES (relaxed; readers observing this then re-read invoke
//      and confirm it equals their initial load)
//   5. Set OPTIMIZED (relaxed; advisory bit for the tier system)
JL_DLLEXPORT int jl_tier_promote_swap(jl_code_instance_t *ci,
                                      jl_callptr_t new_invoke,
                                      void *new_specptr) JL_NOTSAFEPOINT
{
    if (ci == NULL || new_invoke == NULL)
        return 0;
    uint8_t flags = jl_atomic_load_acquire(&ci->flags);
    if (!(flags & JL_CI_FLAGS_TIER_PROMOTING))
        return 0;
    if (flags & JL_CI_FLAGS_TIER_OPTIMIZED)
        return 0;

    jl_atomic_fetch_and_relaxed(&ci->flags,
        (uint8_t)~JL_CI_FLAGS_INVOKE_MATCHES_SPECPTR);
    jl_atomic_store_relaxed(&ci->specptr.fptr, new_specptr);
    jl_atomic_store_release(&ci->invoke, new_invoke);
    jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_INVOKE_MATCHES_SPECPTR);
    jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_TIER_OPTIMIZED);
    jl_atomic_fetch_add_relaxed(&tier_swaps, 1);

    if (tier_debug_enabled()) {
        jl_safe_printf("[tier] swap ci=%p new_invoke=%p new_specptr=%p\n",
                       (void*)ci, (void*)new_invoke, new_specptr);
    }
    return 1;
}

// Mark `ci` as OPTIMIZED without changing invoke/specptr. Used when the
// "promotion" decision is to keep the existing code (e.g., already at the
// target opt level). Caller must have won PROMOTING.
JL_DLLEXPORT int jl_tier_mark_optimized(jl_code_instance_t *ci) JL_NOTSAFEPOINT
{
    if (ci == NULL) return 0;
    uint8_t prior = jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_TIER_OPTIMIZED);
    if (!(prior & JL_CI_FLAGS_TIER_PROMOTING)) return 0;
    return (prior & JL_CI_FLAGS_TIER_OPTIMIZED) ? 0 : 1;
}

// Mark `ci` as a candidate for promotion from T0 (baseline) to T1 (optimized).
//
// The one-shot CAS is implemented with `fetch_or` on the PROMOTING bit:
// returns the *prior* flags value, so the caller that observes the bit
// not-yet-set is the unique winner. Subsequent calls return early.
//
// Already-optimized code instances are also skipped. Construction-time
// full-word stores to `flags` (gf.c) always happen before any caller could
// observe `ci`, so they cannot race with this OR.
JL_DLLEXPORT void jl_tier_enqueue(jl_code_instance_t *ci) JL_NOTSAFEPOINT
{
    if (ci == NULL)
        return;
    jl_atomic_fetch_add_relaxed(&tier_enqueue_calls, 1);
    uint8_t prior = jl_atomic_fetch_or_relaxed(&ci->flags, JL_CI_FLAGS_TIER_PROMOTING);
    if (prior & (JL_CI_FLAGS_TIER_PROMOTING | JL_CI_FLAGS_TIER_OPTIMIZED))
        return; // someone else owns promotion, or it's already done
    jl_atomic_fetch_add_relaxed(&tier_enqueue_wins, 1);
    if (tier_debug_enabled()) {
        // jl_safe_printf is signal-safe: no allocation, no locks held.
        jl_safe_printf("[tier] enqueue ci=%p def=%p\n",
                       (void*)ci, (void*)ci->def);
    }
    // Push onto the queue if the worker is up. If init hasn't run yet
    // (very early codegen, or no worker registered) we still treat this
    // as a "win" — the PROMOTING bit stays set so the CI is never
    // re-enqueued; counted as a drop for visibility.
    if (!jl_atomic_load_acquire(&tier_initialized)) {
        jl_atomic_fetch_add_relaxed(&tier_queue_drops, 1);
        return;
    }
    uv_mutex_lock(&tier_queue_mutex);
    arraylist_push(&tier_queue, ci);
    uv_mutex_unlock(&tier_queue_mutex);
    jl_atomic_fetch_add_relaxed(&tier_queue_pushes, 1);
    uv_async_t *async = tier_wakeup;
    if (async != NULL)
        uv_async_send(async);
}

// Codegen-prologue entry point. Called (once per invocation, currently
// unconditional under threshold=1) from JIT'd T0 function entry blocks.
// `mi` is baked into the IR as a literal pointer. Fast path: load the
// head CI from `mi->cache` and bail if already PROMOTING or OPTIMIZED.
// Slow path delegates to `jl_tier_enqueue`. Must remain JL_NOTSAFEPOINT.
JL_DLLEXPORT void jl_tier_enqueue_mi(jl_method_instance_t *mi) JL_NOTSAFEPOINT
{
    if (mi == NULL)
        return;
    jl_code_instance_t *ci = jl_atomic_load_relaxed(&mi->cache);
    if (ci == NULL)
        return;
    uint8_t flags = jl_atomic_load_relaxed(&ci->flags);
    if (flags & (JL_CI_FLAGS_TIER_PROMOTING | JL_CI_FLAGS_TIER_OPTIMIZED))
        return;
    uint32_t threshold = jl_tier_get_threshold();
    if (threshold > 1) {
        if (!jl_atomic_load_acquire(&tier_initialized))
            return; // count table not ready; will retry on next call
        if (tier_bump_count(ci) < threshold)
            return;
    }
    jl_tier_enqueue(ci);
}

#ifdef __cplusplus
}
#endif
