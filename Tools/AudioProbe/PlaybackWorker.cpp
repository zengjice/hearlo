#include "PlaybackWorker.hpp"
#include <AudioToolbox/AudioWorkInterval.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <stdexcept>

namespace hearlo {
PlaybackWorker::PlaybackWorker(PlaybackFeed& feed, uint32_t rate, uint32_t quantum,
                               uint32_t stallMilliseconds, bool workgroup)
    : feed_(feed), workgroupEnabled_(workgroup) {
    if (!RateConverter::supportsDeviceRate(rate))
        throw std::invalid_argument("Invalid playback worker period");
    PlaybackFeed::validateCallback(rate, quantum);
    worker_ = std::thread([this, rate, quantum, stallMilliseconds] { run(rate, quantum, stallMilliseconds); });
}

PlaybackWorker::~PlaybackWorker() { stop(); }
void PlaybackWorker::stop() {
    stopping_.store(true);
    if (worker_.joinable()) worker_.join();
}
PlaybackWorkerStatistics PlaybackWorker::statistics() const noexcept {
    return {ready_.load(), workgroupEnabled_, stallInjected_.load(), schedulingStatus_.load(), workgroupStatus_.load(),
            joins_.load(), leaves_.load(), intervals_.load(), finishes_.load(), lateIntervals_.load(),
            renderDelayUS_.load(), renderMarginMinUS_.load() == UINT64_MAX ? 0 : renderMarginMinUS_.load(), renderWorkMaxUS_.load()};
}

void PlaybackWorker::run(uint32_t rate, uint32_t quantum, uint32_t stallMilliseconds) noexcept {
    mach_timebase_info_data_t timebase{};
    const auto clockStatus = mach_timebase_info(&timebase);
    if (clockStatus != KERN_SUCCESS) { schedulingStatus_.store(clockStatus); ready_.store(true); return; }
    const double ticksPerSecond = 1e9 * timebase.denom / timebase.numer;
    const auto period = static_cast<uint32_t>(ticksPerSecond * quantum / rate);
    const auto pollTicks = static_cast<uint64_t>(ticksPerSecond / 1000);
    const uint64_t renderDelay = feed_.hasAnalysis() ? period / 2 : 0;
    renderDelayUS_.store(static_cast<uint64_t>(renderDelay * 1e6 / ticksPerSecond));
    // Allocate the group before entering real-time scheduling; interval operations are real-time safe.
    os_workgroup_interval_t group = workgroupEnabled_
        ? AudioWorkIntervalCreate("Hearlo asynchronous playback", OS_CLOCK_MACH_ABSOLUTE_TIME, nullptr) : nullptr;
    if (workgroupEnabled_ && !group) { workgroupStatus_.store(ENOMEM); ready_.store(true); return; }
    thread_time_constraint_policy_data_t policy{period, period / 4, period, true};
    schedulingStatus_.store(thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
        reinterpret_cast<thread_policy_t>(&policy), THREAD_TIME_CONSTRAINT_POLICY_COUNT));
    os_workgroup_join_token_s token{};
    bool joined = false;
    if (schedulingStatus_.load() == KERN_SUCCESS && group) {
        workgroupStatus_.store(os_workgroup_join(group, &token));
        if (!workgroupStatus_.load()) { joined = true; joins_.fetch_add(1); }
    }
    ready_.store(true);
    while (schedulingStatus_.load() == KERN_SUCCESS && !workgroupStatus_.load()) {
        if (feed_.statistics().fault != PlaybackFault::none) break;
        uint64_t capturedAt = 0;
        if (!feed_.pendingHostTime(capturedAt)) {
            if (stopping_.load()) break;
            mach_wait_until(mach_absolute_time() + pollTicks);
            continue;
        }
        const auto now = mach_absolute_time();
        const auto deadline = capturedAt + period;
        if (group || renderDelay) {
            if (!capturedAt || capturedAt > now || deadline <= capturedAt) { workgroupStatus_.store(EINVAL); break; }
            // This block is due at the next nominal callback, not one period after the worker wakes.
            if (now >= deadline) { lateIntervals_.fetch_add(1); workgroupStatus_.store(ETIMEDOUT); break; }
        }
        if (group) {
            workgroupStatus_.store(os_workgroup_interval_start(group, capturedAt, deadline, nullptr));
            if (workgroupStatus_.load()) break;
            intervals_.fetch_add(1);
        }
        auto state = feed_.prepare();
        if (state == PlaybackRead::processed) {
            const auto renderAt = capturedAt + renderDelay;
            while (!stopping_.load() && mach_absolute_time() < renderAt)
                mach_wait_until(std::min(renderAt, mach_absolute_time() + pollTicks));
            const auto renderStarted = mach_absolute_time();
            state = feed_.render();
            const auto finish = mach_absolute_time();
            const auto workUS = static_cast<uint64_t>((finish - renderStarted) * 1e6 / ticksPerSecond);
            renderWorkMaxUS_.store(std::max(renderWorkMaxUS_.load(), workUS));
            if (group || renderDelay) {
                const auto marginUS = finish < deadline ? static_cast<uint64_t>((deadline - finish) * 1e6 / ticksPerSecond) : 0;
                renderMarginMinUS_.store(std::min(renderMarginMinUS_.load(), marginUS));
                if (finish >= deadline) { lateIntervals_.fetch_add(1); workgroupStatus_.store(ETIMEDOUT); }
            }
        }
        if (group) {
            const auto status = os_workgroup_interval_finish(group, nullptr);
            if (!status) finishes_.fetch_add(1);
            if (status) workgroupStatus_.store(status);
            if (!workgroupStatus_.load() && mach_absolute_time() >= deadline) {
                lateIntervals_.fetch_add(1); workgroupStatus_.store(ETIMEDOUT);
            }
        }
        if (state != PlaybackRead::processed || workgroupStatus_.load()) break;
        if (stallMilliseconds && !stallInjected_.load() && feed_.statistics().normalizedFrames >= 24000) {
            stallInjected_.store(true);
            const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(stallMilliseconds);
            while (!stopping_.load() && std::chrono::steady_clock::now() < end)
                mach_wait_until(mach_absolute_time() + pollTicks);
        }
    }
    if (joined) { os_workgroup_leave(group, &token); leaves_.fetch_add(1); }
    if (group) os_release(group);
}
}
