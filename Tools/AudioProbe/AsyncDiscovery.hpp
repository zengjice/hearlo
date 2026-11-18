#pragma once
#import <Foundation/Foundation.h>
#include <atomic>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>

// Own one instance for the audio worker lifetime, across route epochs.
// Query closures must own their inputs; they may finish after this owner closes.
namespace hearlo {

template<class Value>
class AsyncDiscovery {
public:
    struct Result {
        uint64_t generation;
        std::optional<Value> value;
        std::exception_ptr error;
    };

    explicit AsyncDiscovery(bool replaceInvalidated = false) : state_(std::make_shared<State>(replaceInvalidated)) {}
    ~AsyncDiscovery() { close(); }
    AsyncDiscovery(const AsyncDiscovery&) = delete;
    AsyncDiscovery& operator=(const AsyncDiscovery&) = delete;

    bool request(std::function<Value()> query) {
        return request([query = std::move(query)](const std::atomic_bool&) { return query(); });
    }

    bool request(std::function<Value(const std::atomic_bool&)> query) {
        const auto state = state_;
        std::lock_guard<std::mutex> lock(state->mutex);
        const auto generation = state->generation;
        if (state->closed || state->result || state->inFlight >= state->limit ||
            state->inFlightGeneration == generation) return false;
        ++state->inFlight;
        state->inFlightGeneration = generation;
        auto cancelled = std::make_shared<std::atomic_bool>(false);
        state->cancelled = cancelled;
        dispatch_async(state->queue, ^{ @autoreleasepool {
            Result result{generation, std::nullopt, {}};
            try { if (!cancelled->load()) result.value.emplace(query(*cancelled)); }
            catch (...) { result.error = std::current_exception(); }
            std::lock_guard<std::mutex> completed(state->mutex);
            --state->inFlight;
            if (state->inFlightGeneration == generation) state->inFlightGeneration = 0;
            if (!state->closed && state->generation == generation)
                state->result.emplace(std::move(result));
        }});
        return true;
    }

    std::optional<Result> take() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        auto result = std::move(state_->result);
        state_->result.reset();
        return result;
    }

    bool invalidate() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->cancelled) state_->cancelled->store(true);
        ++state_->generation;
        state_->result.reset();
        return state_->inFlight != 0;
    }

    void close() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->closed = true;
        if (state_->cancelled) state_->cancelled->store(true);
        state_->result.reset();
    }

private:
    struct State {
        explicit State(bool replaceInvalidated)
            : queue(dispatch_queue_create("com.gravtice.hearlo.app-discovery",
                    replaceInvalidated ? DISPATCH_QUEUE_CONCURRENT : DISPATCH_QUEUE_SERIAL)),
              limit(replaceInvalidated ? 2 : 1) {}
        dispatch_queue_t queue;
        const unsigned limit;
        std::mutex mutex;
        uint64_t generation = 1, inFlightGeneration = 0;
        unsigned inFlight = 0;
        bool closed = false;
        std::optional<Result> result;
        std::shared_ptr<std::atomic_bool> cancelled;
    };
    std::shared_ptr<State> state_;
};

} // namespace hearlo
