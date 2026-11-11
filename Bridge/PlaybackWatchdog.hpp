#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace hearlo {

enum class WorkerEventKind { prepared, started, progress, finished, rebuilt, membership, processing, controlStage };
enum class WorkerPhase { preparing, activating, running, stopping };
struct WorkerEvent {
    WorkerEventKind kind;
    uint64_t epoch = 1, frames = 0, previousEpoch = 0;
    bool layoutError = false, oldRouteReleased = false;
};

// Monotonic seconds supplied by the supervisor. Only advancing audio callbacks
// renew the running deadline; configuration and route churn cannot hide a stall.
class PlaybackWatchdog {
public:
    explicit PlaybackWatchdog(double now, uint32_t rebuildLimit = 2)
        : deadline_(now + 5), rebuildLimit_(rebuildLimit) {}

    bool expired(double now) const noexcept { return now >= deadline_; }
    uint64_t epoch() const noexcept { return epoch_; }
    uint64_t frames() const noexcept { return frames_; }
    bool progressed() const noexcept { return progressed_; }
    WorkerPhase phase() const noexcept { return phase_; }

    void observe(const WorkerEvent& event, double now) {
        if (expired(now)) throw std::runtime_error("Audio callback progress deadline expired");
        if (event.kind != WorkerEventKind::rebuilt && event.epoch != epoch_)
            throw std::runtime_error("Audio worker reported an unexpected stream epoch");
        switch (event.kind) {
        case WorkerEventKind::prepared:
            if (phase_ == WorkerPhase::preparing) {
                phase_ = WorkerPhase::activating;
                if (epoch_ == 1) deadline_ = std::min(deadline_, now + .5);
            } else if (phase_ != WorkerPhase::activating) {
                throw std::runtime_error("Audio route prepared in an invalid phase");
            }
            break;
        case WorkerEventKind::started:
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
    uint32_t rebuildLimit_;
    uint64_t epoch_ = 1, frames_ = 0;
    WorkerPhase phase_ = WorkerPhase::preparing;
    bool progressed_ = false;
};

}
