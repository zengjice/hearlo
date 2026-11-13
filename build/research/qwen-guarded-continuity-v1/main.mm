#import "DetectorProtocol.h"
#if defined(HEARLO_MFA_LINEAR_MODEL)
#include "AnchoredMfcc/MfaLinearDetector.hpp"
#elif defined(HEARLO_RAW10_MODEL)
#include "Raw10/Raw10ServiceAdapter.hpp"
#else
#include "AcousticDetector.hpp"
#endif
#include "/Users/zengjice/Projects/hearlo/Shared/ProcessResourcesJSON.h"
#ifdef HEARLO_QWEN_METAL
#include "QwenDetector.hpp"
#endif
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <time.h>

namespace {
#if defined(HEARLO_MFA_LINEAR_MODEL)
using ServiceDetector = hearlo::MfaLinearDetector;
#elif defined(HEARLO_RAW10_MODEL)
using ServiceDetector = hearlo::Raw10ServiceAdapter;
#else
using ServiceDetector = hearlo::AcousticDetector;
#endif
NSError *detectorError(const std::exception& error) {
    NSString *message = [NSString stringWithUTF8String:error.what()] ?: @"Detector failed";
    return [NSError errorWithDomain:@"com.gravtice.hearlo.detector" code:1
                          userInfo:@{NSLocalizedDescriptionKey:message}];
}
}

@interface DetectorService : NSObject <HearloDetectorProtocol>
@end

@implementation DetectorService {
    std::unique_ptr<ServiceDetector> _detector;
#ifdef HEARLO_QWEN_METAL
    std::unique_ptr<hearlo::QwenDetector> _qwen;
#endif
    bool _useQwen, _configured;
    uint64_t _revision, _epoch, _generation;
    bool _hasStream;
}

- (void)readResourcesWithReply:(void (^)(NSDictionary<NSString *, id> *))reply {
    reply(hearlo::processResourcesJSON());
}

- (void)configureThreshold:(float)threshold gain:(float)gain revision:(uint64_t)revision
                     reply:(void (^)(NSError *))reply {
    [self configureModel:@"light" threshold:threshold gain:gain revision:revision reply:^(NSString *backend, NSError *error) {
        (void)backend; reply(error);
    }];
}

- (void)configureModel:(NSString *)model threshold:(float)threshold gain:(float)gain revision:(uint64_t)revision
                 reply:(void (^)(NSString *, NSError *))reply {
    try {
        if (![@[@"light", @"qwen-metal"] containsObject:model]) throw std::invalid_argument("Unknown detector model");
        if (!revision || revision <= _revision)
            throw std::invalid_argument("Detector configuration revision must increase");
        _configured = false;
        _useQwen = [model isEqual:@"qwen-metal"];
        NSString *backend = @"onnx-cpu";
        if (_useQwen) {
#ifdef HEARLO_QWEN_METAL
            _detector.reset();
            if (!_qwen) _qwen = std::make_unique<hearlo::QwenDetector>(NSBundle.mainBundle.resourcePath.fileSystemRepresentation, gain);
            else _qwen->configure(gain);
            if (!strstr(_qwen->backend(), "MTL") && !strstr(_qwen->backend(), "Metal"))
                throw std::runtime_error("Qwen Metal backend was not activated");
            backend = @"ggml-metal-f32";
#else
            throw std::runtime_error("This build does not include Qwen Metal");
#endif
        } else {
#ifdef HEARLO_QWEN_METAL
            _qwen.reset();
#endif
            if (!_detector) {
                NSString *path = [NSBundle.mainBundle pathForResource:@"filler" ofType:@"onnx"];
                if (!path) throw std::runtime_error("Bundled acoustic model is missing");
                _detector = std::make_unique<ServiceDetector>(path.fileSystemRepresentation, threshold, gain);
            } else {
                _detector->configure(threshold, gain);
            }
        }
        _revision = revision;
        _configured = true;
        _hasStream = false;
        reply(backend, nil);
    } catch (const std::exception& error) {
        reply(@"unavailable", detectorError(error));
    }
}

- (void)processAudio:(NSData *)audio streamEpoch:(uint64_t)streamEpoch generation:(uint64_t)generation
         firstSample:(uint64_t)firstSample configRevision:(uint64_t)configRevision
               reply:(void (^)(NSArray<NSDictionary<NSString *, NSNumber *> *> *, uint64_t, uint64_t, uint64_t, NSError *))reply {
    try {
        if (!_configured || configRevision != _revision || !streamEpoch || !generation)
            throw std::invalid_argument("Detector is not configured for this request");
        if (audio.length != 160 * sizeof(float) && audio.length != 320 * sizeof(float))
            throw std::invalid_argument("Invalid detector audio packet size");
        if (!_hasStream || streamEpoch != _epoch || generation != _generation) {
#ifdef HEARLO_QWEN_METAL
            if (_useQwen) _qwen->reset(firstSample); else
#endif
            _detector->reset(firstSample);
            _epoch = streamEpoch;
            _generation = generation;
            _hasStream = true;
        }
        auto nextSample = [&]() -> uint64_t {
#ifdef HEARLO_QWEN_METAL
            if (_useQwen) return _qwen->nextSample();
#endif
            return _detector->nextSample();
        };
        if (firstSample != nextSample())
            throw std::invalid_argument("Discontinuous audio requires a new analysis generation");
        std::array<float, 320> samples{};
        std::memcpy(samples.data(), audio.bytes, audio.length);
        const auto wallStart = std::chrono::steady_clock::now();
        timespec cpuStart{}, cpuEnd{};
        const int cpuStartStatus = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpuStart);
        NSMutableArray<NSDictionary<NSString *, NSNumber *> *> *spans = [NSMutableArray array];
        auto collect = [&](const auto& result) {
            for (uint32_t i = 0; i < result.count; ++i) {
                if (!result.frames[i].span) continue;
                const auto& span = *result.frames[i].span;
                [spans addObject:@{@"start":@(span.startSample), @"end":@(span.endSample), @"gain":@(span.gain)}];
            }
        };
#ifdef HEARLO_QWEN_METAL
        if (_useQwen) collect(_qwen->process(samples.data(), static_cast<uint32_t>(audio.length / sizeof(float)))); else
#endif
        collect(_detector->process(samples.data(), static_cast<uint32_t>(audio.length / sizeof(float))));
        const int cpuEndStatus = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpuEnd);
        const uint64_t wallUS = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - wallStart).count();
        const uint64_t cpuUS = cpuStartStatus || cpuEndStatus ? UINT64_MAX :
            static_cast<uint64_t>((cpuEnd.tv_sec - cpuStart.tv_sec) * 1000000000LL + cpuEnd.tv_nsec - cpuStart.tv_nsec) / 1000;
        reply(spans, nextSample(), wallUS, cpuUS, nil);
    } catch (const std::exception& error) {
        _hasStream = false;
        reply(@[], firstSample, 0, 0, detectorError(error));
    }
}
@end

@interface DetectorListener : NSObject <NSXPCListenerDelegate>
@end

@implementation DetectorListener
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)connection {
    (void)listener;
    connection.exportedInterface = HearloDetectorInterface();
    connection.exportedObject = [DetectorService new];
    [connection resume];
    return YES;
}
@end

int main() {
    @autoreleasepool {
        static DetectorListener *delegate = [DetectorListener new];
        NSXPCListener *listener = NSXPCListener.serviceListener;
        listener.delegate = delegate;
        [listener resume];
    }
    return 0;
}
