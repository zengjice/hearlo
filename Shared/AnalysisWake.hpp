#pragma once
#include <dispatch/dispatch.h>
#include <atomic>
#include <new>

namespace hearlo {
// One consumer; input, control and stop can notify concurrently. Recheck state after wait().
class AnalysisWake {
public:
    AnalysisWake() : semaphore_(dispatch_semaphore_create(0)) {
        if (!semaphore_) throw std::bad_alloc();
    }
    AnalysisWake(const AnalysisWake&) = delete;
    AnalysisWake& operator=(const AnalysisWake&) = delete;
    void notify() noexcept {
        if (!pending_.exchange(true)) dispatch_semaphore_signal(semaphore_);
    }
    void wait() noexcept {
        dispatch_semaphore_wait(semaphore_, DISPATCH_TIME_FOREVER);
        // Acquire a concurrent coalesced notification before rechecking the input queue.
        pending_.exchange(false);
    }
    bool waitForOneMillisecond() noexcept {
        if (dispatch_semaphore_wait(semaphore_, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_MSEC)) != 0)
            return false;
        pending_.exchange(false);
        return true;
    }
private:
    dispatch_semaphore_t semaphore_;
    std::atomic<bool> pending_{false};
};
}
