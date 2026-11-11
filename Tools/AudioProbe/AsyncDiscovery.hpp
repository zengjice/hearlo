#pragma once
#import <Foundation/Foundation.h>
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

    AsyncDiscovery() : state_(std::make_shared<State>()) {}
    ~AsyncDiscovery() { close(); }
    AsyncDiscovery(const AsyncDiscovery&) = delete;
    AsyncDiscovery& operator=(const AsyncDiscovery&) = delete;

    bool request(std::function<Value()> query) {
        const auto state = state_;
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->closed || state->inFlight || state->result) return false;
        state->inFlight = true;
        const auto generation = state->generation;
        dispatch_async(state->queue, ^{ @autoreleasepool {
            Result result{generation, std::nullopt, {}};
            try { result.value.emplace(query()); }
            catch (...) { result.error = std::current_exception(); }
            std::lock_guard<std::mutex> completed(state->mutex);
            state->inFlight = false;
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

    void advance(uint64_t generation) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (generation <= state_->generation) throw std::logic_error("Discovery generation must advance");
        state_->generation = generation;
        state_->result.reset();
    }

    void close() {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->closed = true;
        state_->result.reset();
    }

private:
    struct State {
        dispatch_queue_t queue = dispatch_queue_create("com.gravtice.hearlo.app-discovery", DISPATCH_QUEUE_SERIAL);
        std::mutex mutex;
        uint64_t generation = 1;
        bool inFlight = false, closed = false;
        std::optional<Result> result;
    };
    std::shared_ptr<State> state_;
};

} // namespace hearlo
