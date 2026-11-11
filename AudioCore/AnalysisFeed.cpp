#include "hearlo/AnalysisFeed.hpp"
#include <algorithm>
#include <cmath>

namespace hearlo {

void AnalysisFeed::submit(const float* stereo, uint32_t frames, uint64_t sourceStart) noexcept {
    if (!frames) return;
    latestEnd_.store(sourceStart + frames, std::memory_order_release);
    offered_.fetch_add(frames, std::memory_order_relaxed);
    uint32_t offset = 0;
    while (offset < frames) {
        const auto index = static_cast<size_t>(offset) * 2;
        if (!queue_.push({sourceStart + offset, {stereo[index], stereo[index + 1]}})) {
            dropped_.fetch_add(frames - offset, std::memory_order_relaxed);
            break;
        }
        ++offset;
    }
    queued_.fetch_add(offset, std::memory_order_relaxed);
    if (notify_) notify_(notifyContext_);
}

void AnalysisFeed::discardPending() noexcept {
    const auto count = queue_.size();
    Frame frame;
    size_t skipped = 0;
    while (skipped < count && queue_.pop(frame)) ++skipped;
    skipped_.fetch_add(skipped, std::memory_order_relaxed);
    restartSegment();
}

AnalysisRead AnalysisFeed::read(AnalysisChunk& chunk) noexcept {
    chunk.frames = 0;
    Block block{};
    while (block.frames < blockFrames) {
        const auto* next = queue_.front();
        if (!next || (block.frames && next->start != block.start + block.frames)) break;
        Frame frame;
        queue_.pop(frame);
        if (!block.frames) block.start = frame.start;
        std::copy_n(frame.samples.data(), 2, block.samples.data() + block.frames * 2);
        ++block.frames;
    }
    if (!block.frames) return AnalysisRead::empty;
    const auto latest = latestEnd_.load(std::memory_order_acquire);
    const auto end = block.start + block.frames;
    if (latest > end && latest - end >= maxAgeFrames) {
        skipped_.fetch_add(block.frames, std::memory_order_relaxed);
        return AnalysisRead::skipped;
    }
    if (resetPending_ || !generation_ || block.start != expected_) {
        origin_ = block.start;
        resampler_.reset(++generation_);
        segments_.store(generation_, std::memory_order_relaxed);
        resetPending_ = false;
    }
    chunk.streamEpoch = epoch_;
    chunk.generation = generation_;
    chunk.sourceOrigin = origin_;
    chunk.firstSample = resampler_.outputFrames();
    chunk.inputSilent = std::all_of(block.samples.begin(), block.samples.begin() + block.frames * 2,
                                   [](float sample) { return sample == 0; });
    resampler_.process(block.samples.data(), block.frames, chunk.samples.data(),
                       static_cast<uint32_t>(chunk.samples.size()), chunk.frames);
    expected_ = end;
    processed_.fetch_add(block.frames, std::memory_order_relaxed);
    samples_.fetch_add(chunk.frames, std::memory_order_relaxed);
    uint64_t nonzero = 0;
    for (uint32_t i = 0; i < chunk.frames; ++i) if (std::abs(chunk.samples[i]) > 1e-6f) ++nonzero;
    nonzero_.fetch_add(nonzero, std::memory_order_relaxed);
    return AnalysisRead::ready;
}

bool AnalysisFeed::mapInterval(uint64_t streamEpoch, uint64_t generation, uint64_t start, uint64_t end,
                               SourceInterval& result) const noexcept {
    SourceInterval local{};
    if (resetPending_ || streamEpoch != epoch_ || generation != generation_ ||
        !resampler_.mapInterval(generation, start, end, local)) return false;
    result = {origin_ + local.start, origin_ + local.end};
    return true;
}

AnalysisFeedStatistics AnalysisFeed::statistics() const noexcept {
    return {offered_.load(), queued_.load(), dropped_.load(), skipped_.load(),
            processed_.load(), samples_.load(), nonzero_.load(), segments_.load()};
}

}
