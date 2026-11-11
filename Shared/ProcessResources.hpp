#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <mach/mach.h>
#include <mutex>
#include <optional>
#include <sys/resource.h>

namespace hearlo {

struct ProcessResourceSnapshot {
    bool available = false;
    uint64_t samples = 0, errors = 0, observedWallUS = 0, observedCPUUS = 0;
    uint64_t intervalWallUS = 0, intervalCPUUS = 0;
    uint64_t residentBytes = 0, sampledPeakResidentBytes = 0, ageUS = 0;
};

// Control threads only. CPU covers the whole process; RSS is not unique memory.
class ProcessResourceSampler {
public:
    using Clock = std::chrono::steady_clock;
    struct Reading { uint64_t cpuUS, residentBytes; };
    static std::optional<Reading> readSelf() noexcept {
        rusage usage{};
        mach_task_basic_info_data_t memory{};
        mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
        if (getrusage(RUSAGE_SELF, &usage) != 0 ||
            task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&memory), &count) != KERN_SUCCESS ||
            count != MACH_TASK_BASIC_INFO_COUNT) return std::nullopt;
        return Reading{static_cast<uint64_t>(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) * 1000000 +
            static_cast<uint64_t>(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec), memory.resident_size};
    }
    using Reader = std::optional<Reading>(*)();
    explicit ProcessResourceSampler(Reader reader = readSelf) : reader_(reader) {}

    ProcessResourceSnapshot snapshot(Clock::time_point now = Clock::now()) {
        if (!attempted_ || now >= next_) {
            attempted_ = true;
            next_ = now + std::chrono::seconds(1);
            const auto reading = reader_();
            if (!reading || (last_ && reading->cpuUS < last_->cpuUS)) {
                ++value_.errors;
                value_.available = false;
            } else {
                if (!last_) { first_ = *reading; firstAt_ = now; }
                value_.intervalWallUS = last_ ? microseconds(now - lastAt_) : 0;
                value_.intervalCPUUS = last_ ? reading->cpuUS - last_->cpuUS : 0;
                value_.observedWallUS = microseconds(now - firstAt_);
                value_.observedCPUUS = reading->cpuUS - first_.cpuUS;
                value_.residentBytes = reading->residentBytes;
                value_.sampledPeakResidentBytes = std::max(value_.sampledPeakResidentBytes, reading->residentBytes);
                value_.available = true;
                ++value_.samples;
                last_ = reading;
                lastAt_ = now;
            }
        }
        value_.ageUS = last_ ? microseconds(now - lastAt_) : 0;
        return value_;
    }
private:
    static uint64_t microseconds(Clock::duration value) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(value).count());
    }
    Reader reader_;
    bool attempted_ = false;
    Reading first_{};
    std::optional<Reading> last_;
    Clock::time_point firstAt_{}, lastAt_{}, next_{};
    ProcessResourceSnapshot value_;
};

// A late or failed diagnostic reply never changes detector/audio state.
class ProcessResourceMailbox {
public:
    void store(const ProcessResourceSnapshot& value) {
        std::lock_guard<std::mutex> lock(mutex_);
        value_ = value;
        receivedAt_ = Clock::now();
    }
    void reset() { store({}); }
    void unavailable() {
        std::lock_guard<std::mutex> lock(mutex_);
        value_.available = false;
    }
    ProcessResourceSnapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto value = value_;
        if (value.samples) value.ageUS += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now() - receivedAt_).count());
        return value;
    }
private:
    using Clock = ProcessResourceSampler::Clock;
    mutable std::mutex mutex_;
    Clock::time_point receivedAt_{};
    ProcessResourceSnapshot value_;
};

} // namespace hearlo
