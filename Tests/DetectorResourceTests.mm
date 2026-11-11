#import <Foundation/Foundation.h>
#import "DetectorProtocol.h"
#include "../Shared/ProcessResourcesJSON.h"
#include <cstdio>
#include <stdexcept>
#include <thread>

enum class ResourceMode { hold, valid, malformed, transportFailure };
static ResourceMode mode;
static bool holdAudio = false;
static uint64_t resident = 100;
@interface ResourceTestService : NSObject <HearloDetectorProtocol>
@property unsigned requests;
@property(copy) void (^pending)(NSDictionary*);
@property(copy) void (^pendingAudio)(NSArray<NSDictionary<NSString*,NSNumber*>*>*, uint64_t, uint64_t, uint64_t, NSError*);
@property(strong) NSDictionary* value;
@end
@implementation ResourceTestService
- (instancetype)init {
    if ((self = [super init])) {
        hearlo::ProcessResourceSnapshot value;
        value.available = true; value.samples = 2; value.residentBytes = resident; value.sampledPeakResidentBytes = resident;
        value.observedWallUS = value.intervalWallUS = 1000000; value.observedCPUUS = value.intervalCPUUS = 100;
        _value = hearlo::processResourcesJSON(value);
    }
    return self;
}
- (void)configureModel:(NSString*)model threshold:(float)threshold gain:(float)gain revision:(uint64_t)revision reply:(void (^)(NSString*, NSError*))reply {
    (void)model; (void)threshold; (void)gain; (void)revision; reply(@"onnx-cpu", nil);
}
- (void)configureThreshold:(float)threshold gain:(float)gain revision:(uint64_t)revision reply:(void (^)(NSError*))reply {
    (void)threshold; (void)gain; (void)revision; reply(nil);
}
- (void)processAudio:(NSData*)audio streamEpoch:(uint64_t)epoch generation:(uint64_t)generation
         firstSample:(uint64_t)first configRevision:(uint64_t)revision
               reply:(void (^)(NSArray<NSDictionary<NSString*,NSNumber*>*>*,uint64_t,uint64_t,uint64_t,NSError*))reply {
    (void)epoch; (void)generation; (void)revision;
    if (holdAudio) self.pendingAudio = reply;
    else reply(@[], first + audio.length / sizeof(float), 0, 0, nil);
}
- (void)readResourcesWithReply:(void (^)(NSDictionary<NSString*,id>*))reply {
    ++_requests;
    if (mode == ResourceMode::hold) self.pending = reply;
    else reply(mode == ResourceMode::malformed ? @{@"available":@YES} : self.value);
}
@end

static NSMutableArray<ResourceTestService*>* services;
@interface ResourceTestConnection : NSObject
@property(strong) NSXPCInterface* remoteObjectInterface;
@property(copy) void (^interruptionHandler)(void);
@property(copy) void (^invalidationHandler)(void);
@property(strong) ResourceTestService* service;
@property unsigned proxies;
- (instancetype)initWithServiceName:(NSString*)name;
- (id)remoteObjectProxyWithErrorHandler:(void (^)(NSError*))handler;
- (void)resume;
- (void)invalidate;
@end
@implementation ResourceTestConnection
- (instancetype)initWithServiceName:(NSString*)name {
    (void)name;
    if ((self = [super init])) { _service = [ResourceTestService new]; [services addObject:_service]; }
    return self;
}
- (id)remoteObjectProxyWithErrorHandler:(void (^)(NSError*))handler {
    if (++_proxies == 3 && mode == ResourceMode::transportFailure) {
        handler([NSError errorWithDomain:@"test" code:1 userInfo:nil]); return nil;
    }
    return _service;
}
- (void)resume {}
- (void)invalidate { if (self.invalidationHandler) self.invalidationHandler(); }
@end

#define NSXPCConnection ResourceTestConnection
#include "../Detector/DetectorClient.mm"
#undef NSXPCConnection

static void require(bool value, const char* text) { if (!value) throw std::runtime_error(text); }
static void audio(hearlo::DetectorClient& client, uint64_t first) {
    float samples[320]{};
    require(client.submit(samples, 320, 1, 1, first), "Audio submission rejected");
    require(!client.submit(samples, 320, 1, 1, first), "Second unread audio request accepted");
    hearlo::DetectorReply reply;
    require(client.takeReply(reply) && reply.error.empty() && reply.nextSample == first + 320 && client.ready(),
            "Resource diagnostics altered audio state or timeline");
}
static void replyNotifications() {
    mode = ResourceMode::valid;
    holdAudio = true;
    auto wake = std::make_shared<hearlo::AnalysisWake>();
    auto metrics = std::make_shared<hearlo::DetectorRequestMetrics>();
    auto client = std::make_unique<hearlo::DetectorClient>(.8f, .125f, 1, metrics, nullptr, wake);
    require(wake->waitForOneMillisecond() && client->ready(), "Configuration must notify the worker");
    float samples[320]{};
    require(client->submit(samples, 320, 1, 1, 0), "Notification request rejected");
    auto* service = services.lastObject;
    require(!wake->waitForOneMillisecond(), "Unreturned request must keep the bounded wait");
    service.pendingAudio(@[], 320, 0, 0, nil); service.pendingAudio = nil;
    require(wake->waitForOneMillisecond(), "Successful reply notification lost");
    hearlo::DetectorReply reply;
    require(client->takeReply(reply) && reply.error.empty() && !client->takeReply(reply), "Reply must be consumed once");
    require(client->submit(samples, 320, 1, 1, 320), "Deadline request rejected");
    std::this_thread::sleep_for(std::chrono::milliseconds(110));
    require(client->takeReply(reply) && !reply.error.empty(), "Original request deadline must still fail");
    require(wake->waitForOneMillisecond() && !client->takeReply(reply), "Failure must notify and deliver only once");
    const auto failed = metrics->snapshot();
    service.pendingAudio(@[], 640, 0, 0, nil); service.pendingAudio = nil;
    require(metrics->snapshot().timedOut == 1 && metrics->snapshot().succeeded == failed.succeeded &&
        !wake->waitForOneMillisecond(), "Late reply cannot undo timeout or generate new work");
    client.reset();
    std::puts("PASS reply_notifications_preserve_single_delivery_and_deadline");

    metrics = std::make_shared<hearlo::DetectorRequestMetrics>();
    std::weak_ptr<hearlo::AnalysisWake> weak;
    @autoreleasepool {
        wake = std::make_shared<hearlo::AnalysisWake>();
        client = std::make_unique<hearlo::DetectorClient>(.8f, .125f, 1, metrics, nullptr, wake);
        require(wake->waitForOneMillisecond(), "New connection configuration must notify");
        require(client->submit(samples, 320, 1, 1, 0), "Cancellation request rejected");
        service = services.lastObject;
        weak = wake;
        client.reset(); wake.reset();
        require(metrics->snapshot().cancelled == 1 && !weak.expired(), "Pending callback must own only safe shared state");
        service.pendingAudio(@[], 320, 0, 0, nil); service.pendingAudio = nil;
    }
    require(metrics->snapshot().succeeded == 0 && weak.expired(), "Destroyed connection must ignore reply and release notification");
    holdAudio = false;
    std::puts("PASS late_inference_reply_after_client_destruction_releases_notification");
}
int main() {
    @autoreleasepool {
        try {
            services = [NSMutableArray array];
            auto resources = std::make_shared<hearlo::ProcessResourceMailbox>();
            mode = ResourceMode::hold;
            auto old = std::make_unique<hearlo::DetectorClient>(.8f, .125f, 1, nullptr, resources);
            audio(*old, 0);
            auto* previous = services.lastObject;
            require(previous.requests == 1 && !resources->snapshot().available, "First diagnostic request not bounded");
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            audio(*old, 320);
            require(previous.requests == 1, "Hung diagnostics must not accumulate requests");
            std::puts("PASS pending_diagnostics_do_not_block_audio_or_accumulate");
            previous.pending(previous.value);
            require(resources->snapshot().ageUS >= 1100000, "Late diagnostics cannot look freshly sampled");
            std::puts("PASS diagnostic_round_trip_is_included_in_age");
            audio(*old, 640);
            require(previous.requests == 2, "Diagnostic refresh did not resume after completion");
            old.reset();
            mode = ResourceMode::valid; resident = 222;
            {
                hearlo::DetectorClient current(.8f, .125f, 1, nullptr, resources);
                audio(current, 0);
                require(resources->snapshot().available && resources->snapshot().residentBytes == 222, "New connection sample missing");
                previous.pending(previous.value);
                require(resources->snapshot().residentBytes == 222, "Old connection reply overwrote new sample");
                std::puts("PASS late_old_connection_reply_is_ignored");
                for (uint64_t i = 1; i <= 100; ++i) audio(current, i * 320);
                require(services.lastObject.requests == 1, "Diagnostics exceed one request per second");
                std::puts("PASS diagnostic_request_rate_bound");
            }
            require(!resources->snapshot().available, "Destroyed client left resources marked available");
            std::puts("PASS destroyed_connection_marks_sample_unavailable");
            for (auto value : {ResourceMode::malformed, ResourceMode::transportFailure}) {
                mode = value;
                hearlo::DetectorClient current(.8f, .125f, 1, nullptr, resources);
                audio(current, 0); audio(current, 320);
                require(!resources->snapshot().available && resources->snapshot().samples == 0,
                        "Invalid diagnostics must not fabricate resource measurements");
                std::puts(value == ResourceMode::malformed ? "PASS malformed_diagnostics_preserve_audio" :
                          "PASS diagnostic_transport_failure_preserves_audio");
            }
            replyNotifications();
            return 0;
        } catch (const std::exception& error) { std::fprintf(stderr, "FAIL %s\n", error.what()); return 1; }
    }
}
