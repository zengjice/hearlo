#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Research replay bridge. Callers own valid buffers and serialize all calls.
void* hearlo_replay_create(uint32_t sample_rate, uint32_t delay_frames,
                          uint32_t attack_frames, uint32_t release_frames);
void* hearlo_replay_create_decibel_fade(uint32_t sample_rate, uint32_t delay_frames,
                                       uint32_t attack_frames, uint32_t release_frames);
void hearlo_replay_destroy(void* context);
int hearlo_replay_submit(void* context, uint64_t start_sample, uint64_t end_sample, float gain);
int hearlo_replay_submit_for_model(void* context, uint64_t start_sample, uint64_t end_sample, float gain, int qwen);
void hearlo_replay_process(void* context, const float* input, float* output, uint32_t frames);

void* hearlo_rate_create(uint32_t input_rate, uint32_t output_rate, uint32_t channels);
void hearlo_rate_destroy(void* context);
void hearlo_rate_reset(void* context);
uint64_t hearlo_rate_capacity(void* context, uint32_t frames);
int hearlo_rate_process(void* context, const float* input, uint32_t frames,
                        float* output, uint32_t capacity, uint32_t* written);

void* hearlo_analysis_create(uint32_t channels, uint64_t stream_epoch);
void hearlo_analysis_destroy(void* context);
void hearlo_analysis_reset(void* context, uint64_t stream_epoch);
int hearlo_analysis_process(void* context, const float* input, uint32_t frames,
                            float* output, uint32_t capacity, uint32_t* written);
int hearlo_analysis_map(void* context, uint64_t stream_epoch, uint64_t start, uint64_t end,
                        uint64_t* source_start, uint64_t* source_end);

void* hearlo_features_create(void);
void hearlo_features_destroy(void* context);
void hearlo_features_reset(void* context);
uint32_t hearlo_features_capacity(void* context, uint32_t samples);
// Output capacity and written count rows of 40 floats, not individual values.
int hearlo_features_process(void* context, const float* input, uint32_t samples,
                            float* output, uint32_t capacity, uint32_t* written);

#ifdef __cplusplus
}
#endif
