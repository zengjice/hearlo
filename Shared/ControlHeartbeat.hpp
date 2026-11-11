#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <unistd.h>

namespace hearlo {

// Independent of the control thread: its stdout or an OS call may be blocked.
class ControlHeartbeat {
public:
    static constexpr int exitStatus = 75;
    static constexpr auto timeout = std::chrono::seconds(1);
    ControlHeartbeat() : worker_([this] { watch(); }) {}
    ~ControlHeartbeat() {
        { std::lock_guard lock(mutex_); stopping_ = true; }
        changed_.notify_one();
        worker_.join();
    }
    ControlHeartbeat(const ControlHeartbeat&) = delete;
    ControlHeartbeat& operator=(const ControlHeartbeat&) = delete;

    void arm() {
        { std::lock_guard lock(mutex_); if (!deadline_) deadline_ = Clock::now() + timeout; }
        changed_.notify_one();
    }
    void beat() {
        {
            std::lock_guard lock(mutex_);
            if (deadline_) {
                const auto now = Clock::now();
                if (now >= *deadline_) _exit(exitStatus);
                deadline_ = now + timeout;
            }
        }
        changed_.notify_one();
    }

private:
    using Clock = std::chrono::steady_clock;
    void watch() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [this] { return stopping_ || deadline_.has_value(); });
        while (!stopping_) {
            const auto deadline = *deadline_;
            if (changed_.wait_until(lock, deadline, [this, deadline] {
                    return stopping_ || *deadline_ != deadline;
                })) continue;
            // Do not flush, allocate, or wait for the stalled supervisor to drain stdout.
            _exit(exitStatus);
        }
    }
    std::mutex mutex_;
    std::condition_variable changed_;
    std::optional<Clock::time_point> deadline_;
    bool stopping_ = false;
    std::thread worker_;
};

}
