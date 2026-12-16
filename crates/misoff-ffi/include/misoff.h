#ifndef MISOFF_H
#define MISOFF_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MisoffHandle MisoffHandle;

typedef struct MisoffTelemetryC {
    float trigger_activity;
    float attenuation_db;
    float speech_protection;
    float algorithmic_latency_ms;
    float peak_out_dbfs;
    float true_peak_out_dbfs;
    float est_output_dba;
    float dose_pct_weekly_sensitive;
    uint8_t safety_limiting;
    uint8_t shock_guard_active;
    uint8_t feedback_guard_active;
} MisoffTelemetryC;

/* Profile IDs:
 * 0 = Eating & Mouth
 * 1 = Breathing & Sniffing (superseded by 6 in the GUI)
 * 2 = Clicks & Tapping
 * 3 = Universal Balanced
 * 4 = Voice Close-Mic (YouTube / Podcasts / Streams)
 * 5 = Sub-Bass Impacts (Footsteps / Muffled Bass 25-145 Hz)
 * 6 = Intensive chewing (ASMR)
 */
MisoffHandle* misoff_create(uint32_t sample_rate, uint32_t channels, uint32_t profile_id);
MisoffHandle* misoff_create_with_model(
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t profile_id,
    const uint8_t* model_bytes,
    uint32_t model_len,
    float blend_alpha
);
void misoff_destroy(MisoffHandle* handle);

void misoff_set_profile(MisoffHandle* handle, uint32_t profile_id);
void misoff_set_intensity(MisoffHandle* handle, float intensity);
void misoff_set_naturalness_floor(MisoffHandle* handle, float floor_linear);
void misoff_set_safety_ceiling_db(MisoffHandle* handle, float ceiling_db);
void misoff_set_comfort_velvet(MisoffHandle* handle, float velvet_level);
void misoff_set_anti_feedback(MisoffHandle* handle, uint8_t enabled);
void misoff_set_bypass(MisoffHandle* handle, uint8_t bypass);

/* Processes `frame_count` interleaved float32 frames in-place.
 * Returns number of processed frames (0 on invalid arguments).
 */
uint32_t misoff_process_interleaved(
    MisoffHandle* handle,
    float* interleaved_samples,
    uint32_t frame_count
);

void misoff_get_telemetry(const MisoffHandle* handle, MisoffTelemetryC* out_telemetry);
uint32_t misoff_latency_samples(const MisoffHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* MISOFF_H */
