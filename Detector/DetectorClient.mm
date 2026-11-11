#include "DetectorClient.hpp"
#include "../Shared/AnalysisWake.hpp"
#import "DetectorProtocol.h"
#include "../Shared/ProcessResourcesJSON.h"
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace hearlo {
namespace {
using Clock = std::chrono::steady_clock;
using FailureOrigin = DetectorRequestMetrics::FailureOrigin;
using FailureCallback = DetectorRequestMetrics::FailureCallback;
enum class Phase { configuring, ready, busy, reply, failed, stopped };
struct Mailbox {
    std::mutex mutex;
    Phase phase = Phase::configuring;
    Clock::time_point deadline = Clock::now() + std::chrono::seconds(10);
    DetectorReply reply;
    uint64_t serial = 0;
    bool failureDelivered = false;
    Clock::time_point requestStarted;
    Clock::time_point replyReceived;
    uint64_t requestID = 0;
    DetectorRequestMetrics::ReplyTiming replyTiming;
    std::shared_ptr<DetectorRequestMetrics> metrics;
    std::shared_ptr<ProcessResourceMailbox> resources;
    std::shared_ptr<AnalysisWake> wake;
    void notify() noexcept { if (wake) wake->notify(); }
    bool resourcePending = false;
    Clock::time_point nextResourceRequest{};
    explicit Mailbox(std::shared_ptr<DetectorRequestMetrics> value) : metrics(std::move(value)) {}
    void finishRequest(DetectorRequestMetrics::Outcome outcome, FailureOrigin origin = FailureOrigin::none,
                       const FailureCallback& callback = {}) {
        const auto elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now() - requestStarted).count());
        if (outcome == DetectorRequestMetrics::Outcome::cancelled) metrics->finish(outcome, elapsed);
        else metrics->finishFailure(requestID, outcome, elapsed, origin, callback);
    }
    void settleReply(bool consumed) {
        metrics->settleReply(replyTiming, consumed, static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - replyReceived).count()));
    }
};

void fail(Mailbox& state, const char* message,
          FailureOrigin origin, DetectorRequestMetrics::Outcome outcome = DetectorRequestMetrics::Outcome::failed,
          const FailureCallback& callback = {}) {
    if (state.phase == Phase::stopped || state.phase == Phase::failed) return;
    if (state.phase == Phase::busy) state.finishRequest(outcome, origin, callback);
    if (state.phase == Phase::reply) state.settleReply(false);
    state.reply.count = 0;
    state.reply.error = message;
    state.phase = Phase::failed;
    state.notify();
}

void failConnection(const std::shared_ptr<Mailbox>& state, const char* message) {
    std::lock_guard<std::mutex> lock(state->mutex);
    fail(*state, message, FailureOrigin::connection);
}

void failRequest(const std::shared_ptr<Mailbox>& state, uint64_t serial, NSError* error) {
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->serial != serial) return;
    fail(*state, error.localizedDescription.UTF8String ?: "Detector request failed", FailureOrigin::request);
}
}

struct DetectorClient::Impl {
    NSXPCConnection* connection = nil;
    const uint64_t revision;
    std::shared_ptr<Mailbox> state;
    Impl(uint64_t value, std::shared_ptr<DetectorRequestMetrics> metrics) : revision(value),
        state(std::make_shared<Mailbox>(metrics ? std::move(metrics) : std::make_shared<DetectorRequestMetrics>())) {}
};

DetectorClient::DetectorClient(float threshold, float gain, uint64_t configRevision, std::shared_ptr<DetectorRequestMetrics> metrics,
                               std::shared_ptr<ProcessResourceMailbox> resources, std::shared_ptr<AnalysisWake> wake, bool qwen)
    : impl_(std::make_unique<Impl>(configRevision, std::move(metrics))) {
    AcousticDecisionPolicy validate(threshold, gain);
    (void)validate;
    if (!configRevision) throw std::invalid_argument("Detector configuration revision must be nonzero");
    auto state = impl_->state;
    state->metrics->beginConfiguration(qwen ? "qwen-metal" : "light", configRevision);
    if (qwen) state->deadline = Clock::now() + std::chrono::seconds(90);
    state->wake = std::move(wake);
    state->resources = resources ? std::move(resources) : std::make_shared<ProcessResourceMailbox>();
    state->resources->reset();
    impl_->connection = [[NSXPCConnection alloc] initWithServiceName:@"com.gravtice.hearlo.detector"];
    impl_->connection.remoteObjectInterface = HearloDetectorInterface();
    impl_->connection.interruptionHandler = ^{ failConnection(state, "Detector service interrupted"); };
    impl_->connection.invalidationHandler = ^{ failConnection(state, "Detector connection invalidated"); };
    [impl_->connection resume];
    id<HearloDetectorProtocol> service = [impl_->connection remoteObjectProxyWithErrorHandler:^(NSError* error) {
        failRequest(state, 0, error);
    }];
    [service configureModel:qwen ? @"qwen-metal" : @"light" threshold:threshold gain:gain revision:configRevision reply:^(NSString* backend, NSError* error) {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->phase != Phase::configuring) return;
        if (error) fail(*state, error.localizedDescription.UTF8String ?: "Detector configuration failed", FailureOrigin::reply);
        else if (![backend isEqual:(qwen ? @"ggml-metal-f32" : @"onnx-cpu")])
            fail(*state, "Detector activated an unexpected backend", FailureOrigin::reply);
        else if (Clock::now() > state->deadline) fail(*state, "Detector configuration timed out", FailureOrigin::reply);
        else { state->metrics->setBackend(qwen ? "qwen-metal" : "light", backend.UTF8String ?: "unavailable"); state->phase = Phase::ready; state->notify(); }
    }];
}

DetectorClient::~DetectorClient() {
    {
        std::lock_guard<std::mutex> lock(impl_->state->mutex);
        if (impl_->state->phase == Phase::busy) impl_->state->finishRequest(DetectorRequestMetrics::Outcome::cancelled);
        if (impl_->state->phase == Phase::reply) impl_->state->settleReply(false);
        impl_->state->phase = Phase::stopped;
        impl_->state->resources->unavailable();
    }
    [impl_->connection invalidate];
}

bool DetectorClient::ready() const {
    std::lock_guard<std::mutex> lock(impl_->state->mutex);
    return impl_->state->phase == Phase::ready;
}

bool DetectorClient::submit(const float* samples, uint32_t count, uint64_t streamEpoch,
                            uint64_t generation, uint64_t firstSample) {
    if (!samples || (count != 160 && count != 320) || !streamEpoch || !generation)
        throw std::invalid_argument("Invalid detector request");
    auto state = impl_->state;
    uint64_t serial, requestID;
    Clock::time_point requestStarted;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->phase != Phase::ready) return false;
        state->phase = Phase::busy;
        state->requestStarted = Clock::now();
        state->deadline = state->requestStarted + std::chrono::milliseconds(100);
        state->requestID = state->metrics->begin();
        requestID = state->requestID;
        requestStarted = state->requestStarted;
        state->reply = {};
        state->reply.streamEpoch = streamEpoch;
        state->reply.generation = generation;
        state->reply.configRevision = impl_->revision;
        state->reply.firstSample = firstSample;
        state->reply.nextSample = firstSample + count;
        state->reply.requestID = requestID;
        serial = ++state->serial;
    }
    NSData* audio = [NSData dataWithBytes:samples length:count * sizeof(float)];
    id<HearloDetectorProtocol> service = [impl_->connection remoteObjectProxyWithErrorHandler:^(NSError* error) {
        failRequest(state, serial, error);
    }];
    [service processAudio:audio streamEpoch:streamEpoch generation:generation firstSample:firstSample
            configRevision:impl_->revision
                     reply:^(NSArray<NSDictionary<NSString*, NSNumber*>*>* spans, uint64_t nextSample,
                             uint64_t processingWallUS, uint64_t processingCPUUS, NSError* error) {
        const auto arrived = Clock::now();
        std::lock_guard<std::mutex> lock(state->mutex);
        const uint64_t arrivalUS = std::chrono::duration_cast<std::chrono::microseconds>(arrived - requestStarted).count();
        const uint64_t mailboxWaitUS = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - arrived).count();
        const FailureCallback callback{arrivalUS, mailboxWaitUS, processingWallUS, processingCPUUS, true,
            !error && processingCPUUS <= processingWallUS && processingWallUS <= arrivalUS};
        if (state->phase != Phase::busy || state->serial != serial) {
            state->metrics->noteFailureCallback(requestID, callback);
            return;
        }
        if (error) { fail(*state, error.localizedDescription.UTF8String ?: "Detector inference failed", FailureOrigin::reply,
            DetectorRequestMetrics::Outcome::failed, callback); return; }
        if (Clock::now() > state->deadline) { fail(*state, "Detector inference timed out", FailureOrigin::reply,
            DetectorRequestMetrics::Outcome::timedOut, callback); return; }
        if (nextSample != state->reply.nextSample || spans.count > state->reply.spans.size()) {
            fail(*state, "Detector returned an invalid timeline", FailureOrigin::reply,
                 DetectorRequestMetrics::Outcome::failed, callback); return;
        }
        for (NSDictionary<NSString*, NSNumber*>* row in spans) {
            NSNumber* start = row[@"start"], *end = row[@"end"], *gain = row[@"gain"];
            if (!start || !end || !gain || start.unsignedLongLongValue >= end.unsignedLongLongValue ||
                end.unsignedLongLongValue > nextSample || !std::isfinite(gain.floatValue) ||
                gain.floatValue <= 0 || gain.floatValue > 1) {
                fail(*state, "Detector returned an invalid span", FailureOrigin::reply,
                     DetectorRequestMetrics::Outcome::failed, callback); return;
            }
            state->reply.spans[state->reply.count++] = {start.unsignedLongLongValue, end.unsignedLongLongValue, gain.floatValue};
        }
        const auto received = Clock::now();
        state->reply.roundTripUS = std::chrono::duration_cast<std::chrono::microseconds>(received - state->requestStarted).count();
        state->reply.serviceUS = processingWallUS;
        state->replyTiming = state->metrics->finishSuccess(state->requestID, static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(received - state->requestStarted).count()),
            processingWallUS, processingCPUUS);
        state->replyReceived = received;
        state->phase = Phase::reply;
        state->notify();
    }];
    refreshResources();
    return true;
}

void DetectorClient::refreshResources() {
    auto state = impl_->state;
    const auto requestedAt = Clock::now();
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        const auto now = Clock::now();
        if (state->resourcePending || now < state->nextResourceRequest ||
            state->phase == Phase::failed || state->phase == Phase::stopped) return;
        state->resourcePending = true;
        state->nextResourceRequest = now + std::chrono::seconds(1);
    }
    id<HearloDetectorProtocol> service = [impl_->connection remoteObjectProxyWithErrorHandler:^(NSError*) {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->phase == Phase::stopped) return;
        state->resourcePending = false;
        state->resources->unavailable();
    }];
    [service readResourcesWithReply:^(NSDictionary<NSString*, id>* data) {
        auto value = processResourcesFromJSON(data);
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->phase == Phase::stopped) return;
        state->resourcePending = false;
        if (value) {
            value->ageUS += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                Clock::now() - requestedAt).count());
            state->resources->store(*value);
        }
        else state->resources->unavailable();
    }];
}

bool DetectorClient::takeReply(DetectorReply& reply) {
    auto state = impl_->state;
    std::unique_lock<std::mutex> lock(state->mutex);
    if ((state->phase == Phase::configuring || state->phase == Phase::busy) && Clock::now() > state->deadline)
        fail(*state, state->phase == Phase::configuring ? "Detector configuration timed out" : "Detector inference timed out",
             FailureOrigin::poll, DetectorRequestMetrics::Outcome::timedOut);
    if (state->phase == Phase::failed && !state->failureDelivered) {
        state->failureDelivered = true;
        reply = state->reply;
        lock.unlock();
        [impl_->connection invalidate];
        return true;
    }
    if (state->phase != Phase::reply) return false;
    state->reply.consumerUS = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - state->replyReceived).count();
    state->settleReply(true);
    reply = std::move(state->reply);
    state->phase = Phase::ready;
    return true;
}

}
