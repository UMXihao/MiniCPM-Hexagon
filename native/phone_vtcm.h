#ifndef OMNI_PHONE_VTCM_H
#define OMNI_PHONE_VTCM_H

#include <stdint.h>

// V3 batch response extension. The host and DSP must use the same header.
// No pointers, native size_t or 64-bit alignment differences on the wire.
struct phone_vtcm_batch {
    uint32_t requested, granted;
    uint32_t acquires, acquire_us, longest_us;
    uint32_t callbacks, releases;
    uint32_t hvx_ops, hvx_peak, ddr_ops;
};

struct phone_vtcm_state {
    struct phone_vtcm_batch pending;
    uint32_t requests; // only field shared with the asynchronous HAP callback
};

static inline void phone_vtcm_acquired(struct phone_vtcm_state * s, uint32_t us) {
    ++s->pending.acquires;
    s->pending.acquire_us += us;
    if (us > s->pending.longest_us) s->pending.longest_us = us;
}

static inline void phone_vtcm_requested(struct phone_vtcm_state * s) {
    __atomic_fetch_add(&s->requests, 1u, __ATOMIC_RELAXED);
}

static inline void phone_vtcm_hvx(struct phone_vtcm_state * s, uint32_t bytes) {
    ++s->pending.hvx_ops;
    if (bytes > s->pending.hvx_peak) s->pending.hvx_peak = bytes;
}

// The packet thread drains each event once. A release after the response
// belongs to the next response. Callback and grant are different events.
static inline struct phone_vtcm_batch phone_vtcm_take(struct phone_vtcm_state * s, uint32_t granted) {
    struct phone_vtcm_batch b = s->pending;
    const struct phone_vtcm_batch empty = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    s->pending = empty;
    s->pending.requested = b.requested;
    b.granted = granted;
    b.callbacks = __atomic_exchange_n(&s->requests, 0u, __ATOMIC_RELAXED);
    return b;
}

#endif
