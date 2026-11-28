#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace hearlo {

enum class WorkerEventKind { prepared, started, progress, finished, rebuilt, membership, processing, controlStage, sourceObserved };
enum class WorkerPhase { preparing, activating, running, stopping };
struct WorkerEvent {
    WorkerEventKind kind;
    uint64_t epoch = 1, frames = 0, previousEpoch = 0;
    bool layoutError = false, oldRouteReleased = false;
    bool sourceIdle = false;
    bool membershipBacklogged = false;
    bool sourcePlaying = false;
};

// Monotonic seconds supplied by the supervisor. Only advancing audio callbacks
// renew the running deadline. Fresh, verified source-idle progress instead checks
// worker liveness while Core Audio is allowed to suspend an unused source.
class PlaybackWatchdog {
public:
    explicit PlaybackWatchdog(double now, uint32_t rebuildLimit = 2, bool waitForSource = false)
        : deadline_(now + 5), rebuildLimit_(rebuildLimit), waitingForSource_(waitForSource) {}

    bool expired(double now) const noexcept { return now >= std::max(deadline_, membershipDeadline_); }
    uint64_t epoch() const noexcept { return epoch_; }
    uint64_t frames() const noexcept { return frames_; }
    bool progressed() const noexcept { return progressed_; }
    WorkerPhase phase() const noexcept { return phase_; }
    bool waitingForSource() const noexcept { return waitingForSource_; }

    void observe(const WorkerEvent& event, double now) {
        if (expired(now)) throw std::runtime_error("Audio callback progress deadline expired");
        if (event.kind != WorkerEventKind::rebuilt && event.epoch != epoch_)
            throw std::runtime_error("Audio worker reported an unexpected stream epoch");
        switch (event.kind) {
        case WorkerEventKind::sourceObserved:
            if (!waitingForSource_) throw std::runtime_error("Unexpected audio source observation");
            // Standby has no open audio route. Monitor liveness is independent of scan latency.
            deadline_ = now + 1;
            if (event.sourcePlaying) {
                waitingForSource_ = false;
                deadline_ = now + 5;
            }
            break;
        case WorkerEventKind::prepared:
            if (waitingForSource_) throw std::runtime_error("Audio route prepared before playback resumed");
            if (phase_ == WorkerPhase::preparing) {
                phase_ = WorkerPhase::activating;
                if (epoch_ == 1) deadline_ = std::min(deadline_, now + .5);
            } else if (phase_ != WorkerPhase::activating) {
                throw std::runtime_error("Audio route prepared in an invalid phase");
            }
            break;
        case WorkerEventKind::started:
            if (waitingForSource_) throw std::runtime_error("Audio route started before playback resumed");
            if (phase_ == WorkerPhase::preparing || phase_ == WorkerPhase::activating) {
                if (epoch_ == 1 && phase_ == WorkerPhase::preparing) deadline_ = std::min(deadline_, now + .5);
                phase_ = WorkerPhase::running;
            } else if (phase_ != WorkerPhase::running) {
                throw std::runtime_error("Audio route started in an invalid phase");
            }
            break;
        case WorkerEventKind::progress:
            if (phase_ != WorkerPhase::running || event.frames < frames_ || event.layoutError)
                throw std::runtime_error("Invalid audio callback progress");
            if (event.frames > frames_) {
                frames_ = event.frames;
                progressed_ = true;
                deadline_ = now + .5;
                membershipDeadline_ = 0;
                routeConfirmed_ = true;
            } else if (event.sourceIdle) {
                deadline_ = now + .5;
                membershipDeadline_ = 0;
                routeConfirmed_ = true;
            } else if (routeConfirmed_ && event.membershipBacklogged) {
                // A blocked replacement may need one extra scan. Live reports can
                // bridge that gap, but cannot move the cap anchored to real evidence.
                membershipDeadline_ = std::min(deadline_ + .2, now + .2);
            } else {
                membershipDeadline_ = 0;
            }
            break;
        case WorkerEventKind::finished:
            if (phase_ != WorkerPhase::running) throw std::runtime_error("Audio route finished in an invalid phase");
            phase_ = WorkerPhase::stopping;
            break;
        case WorkerEventKind::rebuilt:
            if (phase_ != WorkerPhase::stopping || epoch_ > rebuildLimit_ || event.previousEpoch != epoch_ ||
                event.epoch != epoch_ + 1 || !event.oldRouteReleased)
                throw std::runtime_error("Invalid or excess audio route rebuild");
            ++epoch_;
            frames_ = 0;
            membershipDeadline_ = 0;
            routeConfirmed_ = false;
            phase_ = WorkerPhase::preparing;
            break;
        case WorkerEventKind::membership:
            if (phase_ == WorkerPhase::stopping) throw std::runtime_error("Audio membership changed after stopping");
            break;
        case WorkerEventKind::processing:
            if (phase_ != WorkerPhase::running) throw std::runtime_error("Processing changed outside a running route");
            break;
        case WorkerEventKind::controlStage:
            if (phase_ == WorkerPhase::stopping) throw std::runtime_error("Control stage changed after stopping");
            break;
        }
    }

private:
    double deadline_;
    double membershipDeadline_ = 0;
    uint32_t rebuildLimit_;
    uint64_t epoch_ = 1, frames_ = 0;
    WorkerPhase phase_ = WorkerPhase::preparing;
    bool progressed_ = false;
    bool routeConfirmed_ = false;
    bool waitingForSource_ = false;
};

}
