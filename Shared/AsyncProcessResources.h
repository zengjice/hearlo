#pragma once
#import <Foundation/Foundation.h>
#include "ProcessResources.hpp"
#include <memory>

namespace hearlo {

// Resource queries must never hold up audio progress, supervision, or UI replies.
class AsyncProcessResourceSampler {
public:
    explicit AsyncProcessResourceSampler(ProcessResourceSampler::Reader reader = ProcessResourceSampler::readSelf)
        : state_(std::make_shared<State>(reader)) {}
    AsyncProcessResourceSampler(const AsyncProcessResourceSampler&) = delete;
    AsyncProcessResourceSampler& operator=(const AsyncProcessResourceSampler&) = delete;

    ProcessResourceSnapshot snapshot() {
        const auto state = state_;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (!state->inFlight && Clock::now() >= state->next) {
                state->inFlight = true;
                // The task owns its state and may finish after the caller is destroyed.
                dispatch_async(state->queue, ^{ @autoreleasepool {
                    const auto started = Clock::now();
                    auto value = state->sampler.snapshot(started);
                    if (value.samples)
                        value.ageUS += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                            Clock::now() - started).count());
                    state->mailbox.store(value);
                    std::lock_guard<std::mutex> completed(state->mutex);
                    state->next = Clock::now() + std::chrono::seconds(1);
                    state->inFlight = false;
                }});
            }
        }
        return state->mailbox.snapshot();
    }

private:
    using Clock = ProcessResourceSampler::Clock;
    struct State {
        explicit State(ProcessResourceSampler::Reader reader) : sampler(reader) {}
        dispatch_queue_t queue = dispatch_queue_create("com.gravtice.hearlo.process-resources", DISPATCH_QUEUE_SERIAL);
        std::mutex mutex;
        ProcessResourceSampler sampler;
        ProcessResourceMailbox mailbox;
        Clock::time_point next{};
        bool inFlight = false;
    };
    std::shared_ptr<State> state_;
};

} // namespace hearlo
