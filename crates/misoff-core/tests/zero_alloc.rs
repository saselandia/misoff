//! Real-time guarantee (AGENTS.md §2.3 / §4): `MisoffEngine::process_interleaved` performs
//! zero heap allocations, reallocations or frees, in every profile and mode, from the very
//! first call onward.
//!
//! A counting global allocator records heap traffic only on the thread that armed it, so
//! the test harness's own threads cannot cause false positives.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::*;
use misoff_core::profile::{MisoffConfig, TriggerProfileId};
use misoff_core::MisoffEngine;

struct CountingAlloc;

static EVENTS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
}

fn record() {
    // `try_with` so allocation during thread teardown never panics.
    if ARMED.try_with(|a| a.get()).unwrap_or(false) {
        EVENTS.fetch_add(1, Ordering::Relaxed);
    }
}

// SAFETY: forwards every call unchanged to the system allocator; only adds a counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record();
        System.realloc(ptr, layout, new_size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record();
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Runs `f` and returns how many heap events it caused on this thread.
fn heap_events_during(f: impl FnOnce()) -> usize {
    let before = EVENTS.load(Ordering::Relaxed);
    ARMED.with(|a| a.set(true));
    f();
    ARMED.with(|a| a.set(false));
    EVENTS.load(Ordering::Relaxed) - before
}

#[test]
fn counting_allocator_detects_allocations() {
    // Sanity check of the harness itself: a Vec allocation must be seen.
    let n = heap_events_during(|| {
        let v = std::hint::black_box(vec![0u8; 64]);
        drop(v);
    });
    assert!(n >= 2, "counting allocator missed an alloc/free pair ({n})");
}

/// Mixed trigger / voice / garbage input, prepared before the measured region.
fn test_input(frames: usize, channels: usize) -> Vec<f32> {
    let clicks = click_train(0.6, frames, 21);
    let noise = white_noise(0.02, frames, 22);
    let tone = sine(330.0, 0.2, frames, 0.0);
    let mut mono: Vec<f32> = (0..frames)
        .map(|i| clicks[i] + noise[i] + tone[i])
        .collect();
    // Hot section to drive the limiter and shock guard, plus NaN/Inf sanitization paths.
    for s in &mut mono[frames / 2..(frames / 2 + 4_800).min(frames)] {
        *s *= 8.0;
    }
    mono[1_000] = f32::NAN;
    mono[2_000] = f32::INFINITY;
    mono[3_000] = f32::NEG_INFINITY;
    interleave(&mono, channels)
}

fn assert_zero_alloc(label: &str, mut engine: MisoffEngine, channels: usize, toggle_bypass: bool) {
    let frames = SR as usize; // 1 s = 375 hops
    let mut buf = test_input(frames, channels);
    let cfg = engine.config();
    let bypassed = MisoffConfig {
        bypass: true,
        ..cfg
    };

    let events = heap_events_during(|| {
        // Uneven callback sizes, including single frames and partial hops.
        let blocks = [1usize, 7, 64, 127, 128, 129, 480, 512, 1024, 2048];
        let mut start = 0;
        let mut i = 0;
        while start < buf.len() {
            let frames_now = blocks[i % blocks.len()];
            let end = (start + frames_now * channels).min(buf.len());
            engine.process_interleaved(&mut buf[start..end]);
            let _ = std::hint::black_box(engine.telemetry());
            if toggle_bypass && i % 10 == 5 {
                // Same profile: documented as allocation-free.
                engine.update_config(if i % 20 == 5 { bypassed } else { cfg });
            }
            start = end;
            i += 1;
        }
        // An empty buffer must be a no-op, not an allocation.
        engine.process_interleaved(&mut []);
    });

    assert_eq!(
        events, 0,
        "{label}: {events} heap alloc/realloc/free events inside process_interleaved"
    );
    assert!(
        buf.iter().all(|s| s.is_finite()),
        "{label}: non-finite output"
    );
}

#[test]
fn process_interleaved_never_touches_the_heap() {
    for &channels in &[1usize, 2] {
        for &profile in &TriggerProfileId::EVERY {
            for &(anti_feedback, velvet) in &[(false, 0.0f32), (true, 1.0)] {
                let cfg = MisoffConfig {
                    channels,
                    profile,
                    anti_feedback,
                    comfort_velvet_level: velvet,
                    ..MisoffConfig::default()
                };
                let label = format!("{profile:?} ch={channels} af={anti_feedback} velvet={velvet}");

                // Default hybrid engine (embedded MisoffNetV2) and pure DSP engine.
                let hybrid = MisoffEngine::new(cfg);
                assert!(
                    hybrid.estimator_name().contains("MisoffNetV2"),
                    "embedded model failed to load: {}",
                    hybrid.estimator_name()
                );
                assert_zero_alloc(&format!("hybrid {label}"), hybrid, channels, true);
                assert_zero_alloc(
                    &format!("dsp-only {label}"),
                    MisoffEngine::new_dsp_only(cfg),
                    channels,
                    true,
                );
            }
        }
    }
}

#[test]
fn reset_and_profile_switch_do_not_touch_the_heap() {
    let mut engine = MisoffEngine::new(MisoffConfig::default());
    let mut buf = test_input(4_096, 2);
    let events = heap_events_during(|| {
        for &profile in &TriggerProfileId::EVERY {
            engine.update_config(MisoffConfig {
                profile,
                ..MisoffConfig::default()
            });
            engine.process_interleaved(&mut buf);
            engine.reset();
        }
    });
    assert_eq!(
        events, 0,
        "{events} heap events during profile switches / reset"
    );
}
