#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <mutex>
#include <string>

namespace hearlo {

// Only analysis/XPC/control threads use this; never an audio callback.
class DetectorRequestMetrics {
public:
    enum class Outcome { succeeded, failed, timedOut, cancelled };
    enum class ReplyState { none, pending, consumed, discarded };
    enum class FailureOrigin { none, poll, reply, request, connection };
    struct FailureCallback {
        uint64_t arrivalUS = 0, mailboxWaitUS = 0, processingWallUS = 0, processingCPUUS = 0;
        bool observed = false, serviceTimingValid = false;
    };
    struct FailureTiming {
        uint64_t requestID = 0, elapsedUS = 0;
        Outcome outcome = Outcome::failed;
        FailureOrigin origin = FailureOrigin::none;
        FailureCallback callback;
    };
    struct ReplyTiming {
        uint64_t requestID = 0, roundTripUS = 0, processingWallUS = 0, processingCPUUS = 0;
        uint64_t outsideProcessingUS = 0, consumerWaitUS = 0;
        bool serviceTimingValid = false;
        ReplyState state = ReplyState::none;
    };
    static constexpr std::array<uint64_t, 7> upperBoundsUS{1000, 2000, 5000, 10000, 20000, 50000, 100000};
    struct ConfigurationTiming {
        uint64_t revision = 0, submitted = 0, succeeded = 0, failed = 0, timedOut = 0, cancelled = 0;
        uint64_t successTotalUS = 0, successMaximumUS = 0;
        std::array<uint64_t, upperBoundsUS.size()+1> successBuckets{};
    };
    struct Snapshot {
        ConfigurationTiming configuration;
        std::string model = "light", backend = "unavailable";
        uint64_t submitted = 0, succeeded = 0, failed = 0, timedOut = 0, cancelled = 0, pending = 0;
        std::array<uint64_t, upperBoundsUS.size() + 1> successBuckets{};
        uint64_t successTotalUS = 0, successMaximumUS = 0;
        uint64_t timedReplies = 0, invalidServiceTimings = 0;
        uint64_t consumedReplies = 0, discardedReplies = 0, pendingReplies = 0;
        ReplyTiming lastReply, slowestReply, slowestConsumer;
        FailureTiming lastFailure;
    };
    void beginConfiguration(const std::string& model, uint64_t revision) {
        std::lock_guard<std::mutex> lock(mutex_);
        value_.configuration = {}; value_.configuration.revision = revision;
        value_.model = model; value_.backend = "loading";
    }
    void setBackend(const std::string& model, const std::string& backend) {
        std::lock_guard<std::mutex> lock(mutex_); value_.model=model; value_.backend=backend;
    }
    uint64_t begin() {
        std::lock_guard<std::mutex> lock(mutex_);
        ++value_.submitted; ++value_.pending; ++value_.configuration.submitted;
        return value_.submitted;
    }
    void finish(Outcome outcome, uint64_t microseconds) {
        std::lock_guard<std::mutex> lock(mutex_);
        finishLocked(outcome, microseconds);
    }
    void finishFailure(uint64_t requestID, Outcome outcome, uint64_t elapsedUS,
                       FailureOrigin origin, const FailureCallback& callback) {
        assert(requestID && (outcome == Outcome::failed || outcome == Outcome::timedOut));
        std::lock_guard<std::mutex> lock(mutex_);
        finishLocked(outcome, elapsedUS);
        if (requestID > value_.lastFailure.requestID)
            value_.lastFailure = {requestID, elapsedUS, outcome, origin, callback};
    }
    void noteFailureCallback(uint64_t requestID, const FailureCallback& callback) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (requestID == value_.lastFailure.requestID && !value_.lastFailure.callback.observed)
            value_.lastFailure.callback = callback;
    }
    ReplyTiming finishSuccess(uint64_t requestID, uint64_t roundTripUS,
                              uint64_t processingWallUS, uint64_t processingCPUUS) {
        std::lock_guard<std::mutex> lock(mutex_);
        finishLocked(Outcome::succeeded, roundTripUS);
        const bool valid = processingCPUUS <= processingWallUS && processingWallUS <= roundTripUS;
        ReplyTiming timing{requestID, roundTripUS, processingWallUS, processingCPUUS,
            valid ? roundTripUS - processingWallUS : 0, 0, valid, ReplyState::pending};
        ++value_.timedReplies; ++value_.pendingReplies;
        if (!valid) ++value_.invalidServiceTimings;
        value_.lastReply = timing;
        if (!value_.slowestReply.requestID || roundTripUS > value_.slowestReply.roundTripUS)
            value_.slowestReply = timing;
        return timing;
    }
    void settleReply(ReplyTiming timing, bool consumed, uint64_t consumerWaitUS) {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(value_.pendingReplies > 0);
        --value_.pendingReplies;
        if (consumed) ++value_.consumedReplies;
        else ++value_.discardedReplies;
        timing.consumerWaitUS = consumerWaitUS;
        timing.state = consumed ? ReplyState::consumed : ReplyState::discarded;
        if (value_.lastReply.requestID == timing.requestID) value_.lastReply = timing;
        if (value_.slowestReply.requestID == timing.requestID) value_.slowestReply = timing;
        if (consumed && (!value_.slowestConsumer.requestID || consumerWaitUS > value_.slowestConsumer.consumerWaitUS))
            value_.slowestConsumer = timing;
    }
    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return value_;
    }
private:
    void finishLocked(Outcome outcome, uint64_t microseconds) {
        assert(value_.pending > 0);
        --value_.pending;
        auto& configuration = value_.configuration;
        switch (outcome) {
        case Outcome::succeeded:
            ++configuration.succeeded;
            ++configuration.successBuckets[std::lower_bound(upperBoundsUS.begin(), upperBoundsUS.end(), microseconds)-upperBoundsUS.begin()];
            configuration.successTotalUS += microseconds;
            configuration.successMaximumUS = std::max(configuration.successMaximumUS, microseconds);
            break;
        case Outcome::failed: ++configuration.failed; break;
        case Outcome::timedOut: ++configuration.timedOut; break;
        case Outcome::cancelled: ++configuration.cancelled; break;
        }
        switch (outcome) {
        case Outcome::succeeded: {
            ++value_.succeeded;
            const auto bucket = std::lower_bound(upperBoundsUS.begin(), upperBoundsUS.end(), microseconds) - upperBoundsUS.begin();
            ++value_.successBuckets[bucket];
            value_.successTotalUS += microseconds;
            value_.successMaximumUS = std::max(value_.successMaximumUS, microseconds);
            break;
        }
        case Outcome::failed: ++value_.failed; break;
        case Outcome::timedOut: ++value_.timedOut; break;
        case Outcome::cancelled: ++value_.cancelled; break;
        }
    }
    mutable std::mutex mutex_;
    Snapshot value_;
};

}
