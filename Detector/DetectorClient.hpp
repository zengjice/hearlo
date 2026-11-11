#pragma once

#include "AcousticDecisionPolicy.hpp"
#include "DetectorRequestMetrics.hpp"
#include "../Shared/ProcessResources.hpp"
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace hearlo {

class AnalysisWake;

struct DetectorReply {
    uint64_t streamEpoch = 0, generation = 0, configRevision = 0;
    uint64_t firstSample = 0, nextSample = 0;
    uint64_t requestID = 0, roundTripUS = 0, serviceUS = 0, consumerUS = 0;
    std::array<DetectorSpan, 8> spans{};
    uint32_t count = 0;
    std::string error;
};

// Analysis-worker only; never called from a real-time callback. At most one
// request or unread reply exists. XPC callbacks own a mailbox, not audio objects.
class DetectorClient {
public:
    DetectorClient(float threshold, float gain, uint64_t configRevision,
                   std::shared_ptr<DetectorRequestMetrics> metrics = {},
                   std::shared_ptr<ProcessResourceMailbox> resources = {},
                   std::shared_ptr<AnalysisWake> wake = {}, bool qwen = false);
    ~DetectorClient();
    DetectorClient(const DetectorClient&) = delete;
    DetectorClient& operator=(const DetectorClient&) = delete;
    bool ready() const;
    bool submit(const float* samples, uint32_t count, uint64_t streamEpoch,
                uint64_t generation, uint64_t firstSample);
    // A deadline or service error yields one error reply, then stays disabled.
    // Recreate the client explicitly to retry or change its configuration.
    bool takeReply(DetectorReply& reply);

private:
    void refreshResources();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
