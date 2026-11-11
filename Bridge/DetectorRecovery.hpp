#pragma once
#include <cstdint>

namespace hearlo {

enum class RecoveryPhase { idle, waiting, retrying, exhausted };

// Owned by the supervisor queue. The budget is reset only by a user command,
// never by a successful inference, route rebuild, or repeated failure report.
class DetectorRecovery {
public:
    void reset(bool enabled, uint64_t revision, uint32_t attempts = 0) noexcept {
        enabled_ = enabled;
        revision_ = revision;
        attempts_ = attempts;
        phase_ = RecoveryPhase::idle;
    }
    void cancel() noexcept { enabled_ = false; phase_ = RecoveryPhase::idle; }
    void observe(uint64_t revision, bool failed, bool ready, double now) noexcept {
        if (!enabled_ || revision != revision_) return;
        if (ready) { phase_ = RecoveryPhase::idle; return; }
        if (!failed || phase_ == RecoveryPhase::waiting || phase_ == RecoveryPhase::exhausted) return;
        if (attempts_ == 2) { phase_ = RecoveryPhase::exhausted; return; }
        phase_ = RecoveryPhase::waiting;
        deadline_ = now + (attempts_ == 0 ? 1 : 5);
    }
    bool due(double now) const noexcept {
        return enabled_ && phase_ == RecoveryPhase::waiting && now >= deadline_;
    }
    void sent(uint64_t revision) noexcept {
        ++attempts_;
        revision_ = revision;
        phase_ = RecoveryPhase::retrying;
    }
    RecoveryPhase phase() const noexcept { return phase_; }
    uint32_t attempts() const noexcept { return attempts_; }

private:
    bool enabled_ = false;
    uint64_t revision_ = 0;
    uint32_t attempts_ = 0;
    double deadline_ = 0;
    RecoveryPhase phase_ = RecoveryPhase::idle;
};
}
