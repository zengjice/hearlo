#include "DetectorClient.hpp"
#include "DetectorRequestMetricsJSON.h"
#import <Foundation/Foundation.h>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {
using Clock = std::chrono::steady_clock;
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void emit(NSDictionary* value) {
    auto data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingSortedKeys error:nil];
    fwrite(data.bytes, 1, data.length, stdout); fputc('\n', stdout); fflush(stdout);
}
hearlo::DetectorReply receive(hearlo::DetectorClient& client) {
    auto end = Clock::now() + std::chrono::seconds(2);
    hearlo::DetectorReply reply;
    while (!client.takeReply(reply)) {
        require(Clock::now() < end, "Missing bounded reply");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return reply;
}
void waitGo() { std::string line; require(static_cast<bool>(std::getline(std::cin, line)) && line == "go", "Expected controller command"); }
}
int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            require(argc == 2, "Expected detector timing scenario");
            const std::string scenario = argv[1];
            const bool replyLifecycle = scenario == "delayed_consumption" || scenario == "discard_reply";
            const bool timeout = scenario == "timeout" || scenario == "reply_timeout";
            require(timeout || scenario == "cancel" || scenario == "connection_error" || replyLifecycle, "Unknown scenario");
            auto metrics = std::make_shared<hearlo::DetectorRequestMetrics>();
#if defined(HEARLO_MFA_LINEAR_MODEL)
            constexpr float threshold = .9872376885394987f;
#elif defined(HEARLO_RAW10_MODEL)
            constexpr float threshold = .995f;
#else
            constexpr float threshold = .8f;
#endif
            auto client = std::make_unique<hearlo::DetectorClient>(threshold, .12589254f, 1, metrics);
            const auto configureEnd = Clock::now() + std::chrono::seconds(11);
            while (!client->ready()) {
                hearlo::DetectorReply error;
                require(!client->takeReply(error), "Detector configuration failed");
                require(Clock::now() < configureEnd, "Configuration exceeded bounded deadline");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            require(metrics->snapshot().submitted == 0, "Configuration must not be counted as inference");
            std::array<float, 320> samples{};
            require(client->submit(samples.data(), 320, 1, 1, 0), "Initial request rejected");
            require(receive(*client).error.empty(), "Initial request failed");
            require(metrics->snapshot().timedReplies == 1 && metrics->snapshot().consumedReplies == 1 &&
                metrics->snapshot().invalidServiceTimings == 0, "Real service timing is missing or invalid");
            emit(@{@"event":@"ready", @"pid":@(getpid()), @"metrics":hearlo::detectorRequestMetricsJSON(metrics->snapshot())});
            waitGo();
            require(client->submit(samples.data(), 320, 1, 1, 320), "Fault request rejected");
            require(!client->submit(samples.data(), 320, 1, 1, 320), "Second pending request accepted");
            emit(@{@"event":@"submitted", @"metrics":hearlo::detectorRequestMetricsJSON(metrics->snapshot())});
            if (scenario == "reply_timeout") {
                const auto deadline = Clock::now() + std::chrono::seconds(3);
                while (metrics->snapshot().pending) {
                    require(Clock::now() < deadline, "Expected reply callback to settle its own deadline");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            if (replyLifecycle) {
                const auto deadline = Clock::now() + std::chrono::seconds(2);
                while (metrics->snapshot().succeeded != 2) {
                    require(Clock::now() < deadline, "Reply did not arrive before consumer delay");
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                const auto pending = metrics->snapshot();
                require(pending.pendingReplies == 1 && pending.consumedReplies == 1, "Reply was consumed prematurely");
                emit(@{@"event":@"reply_arrived", @"metrics":hearlo::detectorRequestMetricsJSON(pending)});
                waitGo();
                if (scenario == "discard_reply") client.reset();
                else require(receive(*client).error.empty(), "Delayed consumption changed a valid response");
                const auto final = metrics->snapshot();
                require(final.timedReplies == 2 && final.invalidServiceTimings == 0 && final.pendingReplies == 0 &&
                    final.consumedReplies == (scenario == "discard_reply" ? 1u : 2u) &&
                    final.discardedReplies == (scenario == "discard_reply" ? 1u : 0u), "Reply lifecycle accounting mismatch");
                require(final.lastReply.consumerWaitUS >= 50000 && final.lastReply.roundTripUS == pending.lastReply.roundTripUS,
                    "Consumer delay must be measured outside the original request round trip");
                client.reset();
                emit(@{@"event":@"completed", @"metrics":hearlo::detectorRequestMetricsJSON(metrics->snapshot())});
                return 0;
            }
            if (scenario == "cancel") client.reset();
            else {
                const auto reply = receive(*client);
                require(!reply.error.empty(), "Fault request unexpectedly succeeded");
                hearlo::DetectorReply duplicate;
                require(!client->takeReply(duplicate), "Failure delivered twice");
            }
            const auto settled = metrics->snapshot();
            require(settled.submitted == 2 && settled.succeeded == 1 && settled.pending == 0, "Fault accounting mismatch");
            require(settled.timedOut == timeout && settled.failed == (scenario == "connection_error") &&
                settled.cancelled == (scenario == "cancel"), "Incorrect fault classification");
            if (timeout) {
                require(settled.lastFailure.requestID == 2 && settled.lastFailure.elapsedUS >= 100000,
                    "Failure must identify and time the actual request");
                require(settled.lastFailure.origin == (scenario == "reply_timeout" ?
                    hearlo::DetectorRequestMetrics::FailureOrigin::reply : hearlo::DetectorRequestMetrics::FailureOrigin::poll),
                    "Do not conflate polling deadlines and callback deadlines");
                if (scenario == "reply_timeout") require(settled.lastFailure.callback.observed &&
                    settled.lastFailure.callback.arrivalUS >= 100000 && settled.lastFailure.callback.serviceTimingValid,
                    "Callback timeout must keep the actual late service timing");
            } else if (scenario == "connection_error") {
                require(settled.lastFailure.requestID == 2 &&
                    (settled.lastFailure.origin == hearlo::DetectorRequestMetrics::FailureOrigin::connection ||
                     settled.lastFailure.origin == hearlo::DetectorRequestMetrics::FailureOrigin::request),
                    "Transport failure must retain its fixed source and request ID");
            } else require(settled.lastFailure.requestID == 0, "Cancellation is not a request failure");
            emit(@{@"event":@"settled", @"metrics":hearlo::detectorRequestMetricsJSON(settled)});
            waitGo();
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            client.reset();
            auto final = metrics->snapshot();
            require(final.submitted == settled.submitted && final.succeeded == settled.succeeded && final.failed == settled.failed &&
                final.timedOut == settled.timedOut && final.cancelled == settled.cancelled && final.pending == 0 &&
                final.successBuckets == settled.successBuckets && final.successTotalUS == settled.successTotalUS,
                "Late callbacks or destruction changed settled outcomes");
            emit(@{@"event":@"completed", @"metrics":hearlo::detectorRequestMetricsJSON(final)}); return 0;
        } catch (const std::exception& error) { emit(@{@"event":@"failed", @"message":@(error.what())}); return 1; }
    }
}
