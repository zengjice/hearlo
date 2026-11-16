#pragma once
#include "hearlo/PlaybackFeed.hpp"
#include <atomic>
#include <cstdint>
#include <thread>

namespace hearlo {
struct PlaybackWorkerStatistics {
    bool ready, workgroupEnabled, stallInjected;
    int32_t schedulingStatus, workgroupStatus;
    uint64_t joins, leaves, intervals, finishes, lateIntervals;
    uint64_t renderDelayUS, renderMarginMinUS, renderWorkMaxUS;
};

class PlaybackWorker {
public:
    PlaybackWorker(PlaybackFeed& feed, uint32_t rate, uint32_t quantum, uint32_t stallMilliseconds, bool workgroup);
    ~PlaybackWorker();
    void stop();
    PlaybackWorkerStatistics statistics() const noexcept;

private:
    void run(uint32_t rate, uint32_t quantum, uint32_t stallMilliseconds) noexcept;
    PlaybackFeed& feed_;
    const bool workgroupEnabled_;
    std::atomic<bool> stopping_{false}, ready_{false}, stallInjected_{false};
    std::atomic<int32_t> schedulingStatus_{-1}, workgroupStatus_{0};
    std::atomic<uint64_t> joins_{0}, leaves_{0}, intervals_{0}, finishes_{0}, lateIntervals_{0};
    std::atomic<uint64_t> renderDelayUS_{0}, renderMarginMinUS_{UINT64_MAX}, renderWorkMaxUS_{0};
    std::thread worker_;
};
}
