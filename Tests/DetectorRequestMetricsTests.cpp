#include "DetectorRequestMetrics.hpp"
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <thread>

void require(bool value, const char* message) {
    if (!value) { std::cerr << message << '\n'; std::exit(1); }
}
void consistent(const hearlo::DetectorRequestMetrics::Snapshot& s) {
    require(s.submitted == s.succeeded + s.failed + s.timedOut + s.cancelled + s.pending, "Every request has exactly one outcome or is pending");
    require(std::accumulate(s.successBuckets.begin(), s.successBuckets.end(), uint64_t{0}) == s.succeeded, "Histogram covers only successful requests");
    require(s.timedReplies == s.consumedReplies + s.discardedReplies + s.pendingReplies,
        "Every measured successful reply is consumed, discarded or pending");
    require(s.timedReplies <= s.succeeded && s.invalidServiceTimings <= s.timedReplies,
        "Timing detail cannot invent successful replies");
}
int main() {
    using Metrics = hearlo::DetectorRequestMetrics;
    Metrics metrics;
    {
        Metrics switching;
        switching.beginConfiguration("light", 1);
        switching.finish(Metrics::Outcome::succeeded, (switching.begin(), 1000));
        switching.beginConfiguration("qwen-metal", 2);
        switching.setBackend("qwen-metal", "ggml-metal-f32");
        switching.finish(Metrics::Outcome::succeeded, (switching.begin(), 25000));
        auto snapshot = switching.snapshot();
        require(snapshot.succeeded == 2 && snapshot.configuration.succeeded == 1 &&
            snapshot.configuration.successTotalUS == 25000 && snapshot.configuration.successMaximumUS == 25000 &&
            snapshot.configuration.revision == 2 && snapshot.backend == "ggml-metal-f32",
            "Current model timings must exclude the previous model without losing lifetime diagnostics");
        switching.beginConfiguration("light", 3);
        require(switching.snapshot().configuration.submitted == 0 && switching.snapshot().succeeded == 2,
            "Loading a new model must not reuse earlier inference timings");
    }
    {
        Metrics failures;
        const auto first = failures.begin();
        failures.finishFailure(first, Metrics::Outcome::timedOut, 101000,
                               Metrics::FailureOrigin::poll, {});
        auto state = failures.snapshot();
        require(state.lastFailure.requestID == first && state.lastFailure.elapsedUS == 101000 &&
            !state.lastFailure.callback.observed, "Polling timeout must not invent a reply or model timing");
        const auto success = failures.finishSuccess(failures.begin(), 2000, 1000, 500);
        failures.settleReply(success, true, 50);
        failures.begin(); failures.finish(Metrics::Outcome::cancelled, 20);
        require(failures.snapshot().lastFailure.requestID == first,
            "Successful retry and cancellation must preserve the last failure");
        const Metrics::FailureCallback callback{150000, 300, 1200, 600, true, true};
        failures.noteFailureCallback(first, callback);
        state = failures.snapshot(); consistent(state);
        require(state.lastFailure.callback.arrivalUS == 150000 && state.lastFailure.callback.mailboxWaitUS == 300 &&
            state.lastFailure.elapsedUS == 101000 && state.timedOut == 1 && state.succeeded == 1 &&
            state.cancelled == 1 && state.pending == 0 && state.successMaximumUS == 2000,
            "Late timing enriches the same failure without changing its time or settled outcomes");
        failures.noteFailureCallback(first, {200000, 1000, 2000, 900, true, true});
        require(failures.snapshot().lastFailure.callback.arrivalUS == 150000,
            "Duplicate late callbacks cannot overwrite first observed failure timing");
        const auto newer = failures.begin();
        failures.finishFailure(newer, Metrics::Outcome::failed, 4000, Metrics::FailureOrigin::reply,
                               {3900, 20, 4000, 5000, true, false});
        failures.noteFailureCallback(first, callback);
        state = failures.snapshot(); consistent(state);
        require(state.lastFailure.requestID == newer && state.lastFailure.origin == Metrics::FailureOrigin::reply &&
            state.lastFailure.callback.arrivalUS == 3900 && !state.lastFailure.callback.serviceTimingValid &&
            state.failed == 1, "Old client callbacks cannot replace newer failures; invalid service time stays marked invalid");
    }
    {
        Metrics detail;
        auto first = detail.finishSuccess(detail.begin(), 64000, 1000, 800);
        consistent(detail.snapshot());
        require(first.serviceTimingValid && first.outsideProcessingUS == 63000,
            "Long round trip can occur outside model processing");
        detail.settleReply(first, true, 35000);
        auto second = detail.finishSuccess(detail.begin(), 80000, 79000, 1000);
        detail.settleReply(second, false, 2000);
        auto third = detail.finishSuccess(detail.begin(), 1000, 2000, 500);
        require(!third.serviceTimingValid && third.outsideProcessingUS == 0,
            "Invalid service timing must not underflow or reject a valid reply");
        detail.settleReply(third, true, 50000);
        auto fourth = detail.finishSuccess(detail.begin(), 1000, 500, 600);
        detail.settleReply(fourth, true, 20);
        auto state = detail.snapshot(); consistent(state);
        require(state.succeeded == 4 && state.invalidServiceTimings == 2 && state.consumedReplies == 3 &&
            state.discardedReplies == 1 && state.pendingReplies == 0, "Reply lifecycle is separate from request success");
        require(state.slowestReply.requestID == 2 && state.slowestReply.processingWallUS == 79000 &&
            state.slowestReply.processingCPUUS == 1000 && state.slowestReply.state == Metrics::ReplyState::discarded,
            "Preserve correlated slow response and its discarded outcome");
        require(state.slowestConsumer.requestID == 3 && state.slowestConsumer.consumerWaitUS == 50000 &&
            state.lastReply.requestID == 4, "Slow consumption must remain distinguishable from the last response");
    }
    consistent(metrics.snapshot());
    for (auto value : {0u, 1000u, 1001u, 2000u, 2001u, 5000u, 5001u, 10000u, 10001u, 20000u, 20001u, 50000u, 50001u, 100000u, 100001u}) {
        metrics.begin(); metrics.finish(Metrics::Outcome::succeeded, value);
    }
    auto s = metrics.snapshot();
    require(s.successBuckets == std::array<uint64_t, 8>{2,2,2,2,2,2,2,1}, "Inclusive upper-bound bucket edges");
    require(s.successMaximumUS == 100001 && s.successTotalUS == 376007, "Successful timing sum and maximum");
    for (auto outcome : {Metrics::Outcome::failed, Metrics::Outcome::timedOut, Metrics::Outcome::cancelled}) {
        metrics.begin(); metrics.finish(outcome, 999999);
    }
    metrics.begin(); s = metrics.snapshot(); consistent(s);
    require(s.failed == 1 && s.timedOut == 1 && s.cancelled == 1 && s.pending == 1 && s.successMaximumUS == 100001,
        "Failures, timeouts, cancellation and pending requests must remain visible outside success histogram");
    metrics.finish(Metrics::Outcome::cancelled, 0);
    std::atomic<bool> done{false};
    std::thread writer([&] {
        for (unsigned i = 0; i < 10000; ++i) {
            const auto id = metrics.begin();
            const auto timing = metrics.finishSuccess(id, 500, 200, 100);
            metrics.settleReply(timing, true, 300);
        }
        done.store(true);
    });
    while (!done.load()) consistent(metrics.snapshot());
    writer.join(); consistent(metrics.snapshot());
    require(metrics.snapshot().submitted == 10019 && metrics.snapshot().pending == 0, "All concurrent observations settled");
    require(metrics.snapshot().timedReplies == 10000 && metrics.snapshot().consumedReplies == 10000 &&
        metrics.snapshot().pendingReplies == 0, "Concurrent reply consumption settles exactly once");
    std::cout << "PASS: boundaries, outcomes, pending and consistent concurrent snapshots\n";
}
