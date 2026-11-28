#import "BridgeController.h"
#include "../Shared/ControlHeartbeat.hpp"
#include "../Shared/SourceActivityClock.hpp"
#include "PlaybackWatchdog.hpp"
#include "DetectorRecovery.hpp"
#include "../Tools/AudioProbe/RouteLock.hpp"
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <poll.h>
#include <unistd.h>

namespace {
constexpr double controllerLeaseSeconds = 5;
enum class IdleRecovery { available, releasingWorker, attempted };
#if defined(HEARLO_MFA_LINEAR_MODEL)
NSString *const acousticThresholdArgument = @"0.9872376885394987";
#elif defined(HEARLO_RAW10_MODEL)
NSString *const acousticThresholdArgument = @"0.995";
#else
NSString *const acousticThresholdArgument = @"0.8";
#endif
NSString *processingConfigurationError(BOOL enabled, NSString *strength) {
#if defined(HEARLO_RAW10_MODEL)
    if (enabled && ![strength isEqual:@"strong"])
        return @"此实验模型仅支持强力处理，请选择强力或关闭处理。";
#else
    (void)enabled; (void)strength;
#endif
    return nil;
}
NSString *const controllerTimeoutNotice = @"界面响应超时，已恢复原声。请重新开启处理。";
double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
NSData *json(id object) {
    return [NSJSONSerialization dataWithJSONObject:object options:NSJSONWritingSortedKeys error:nil];
}
uint64_t number(NSDictionary *event, NSString *key) {
    id value = event[key];
    if (![value isKindOfClass:NSNumber.class] || !std::isfinite([value doubleValue]) ||
        [value doubleValue] < 0 || std::floor([value doubleValue]) != [value doubleValue])
        throw std::runtime_error("Invalid numeric audio worker event field");
    return [value unsignedLongLongValue];
}
NSDictionary *sourceActivityAtReceipt(NSDictionary *event, uint64_t receivedAtUs) {
    NSDictionary *source = event[@"source_activity"];
    if (![source isKindOfClass:NSDictionary.class]) return event;
    NSMutableDictionary *activity = [source mutableCopy];
    [activity removeObjectForKey:@"observation_age_us"];
    if (source[@"observed_at_continuous_us"]) {
        const auto observed = number(source, @"observed_at_continuous_us");
        if (observed && observed <= receivedAtUs) activity[@"observation_age_us"] = @(receivedAtUs - observed);
        [activity removeObjectForKey:@"observed_at_continuous_us"];
    }
    NSMutableDictionary *received = [event mutableCopy];
    received[@"source_activity"] = activity;
    return received;
}

hearlo::WorkerEvent parseEvent(NSDictionary *event) {
    using K = hearlo::WorkerEventKind;
    NSString *name = event[@"event"];
    if (![name isKindOfClass:NSString.class]) throw std::runtime_error("Missing audio worker event name");
    K kind;
    if ([name isEqual:@"route_prepared"]) kind = K::prepared;
    else if ([name isEqual:@"started"]) kind = K::started;
    else if ([name isEqual:@"progress"]) kind = K::progress;
    else if ([name isEqual:@"finished"]) kind = K::finished;
    else if ([name isEqual:@"route_rebuild"]) kind = K::rebuilt;
    else if ([name isEqual:@"app_sources_changed"]) kind = K::membership;
    else if ([name isEqual:@"processing_requested"]) kind = K::processing;
    else if ([name isEqual:@"source_observed"]) kind = K::sourceObserved;
    else if ([name isEqual:@"control_stage"]) {
        if (![@[@"app_discovery", @"tap_update", @"idle"] containsObject:event[@"stage"] ?: NSNull.null])
            throw std::runtime_error("Invalid audio control stage");
        kind = K::controlStage;
    }
    else throw std::runtime_error("Unknown audio worker event");
    hearlo::WorkerEvent result{kind};
    if (kind == K::rebuilt) {
        result.epoch = number(event, @"next_stream_epoch");
        result.previousEpoch = number(event, @"previous_stream_epoch");
        result.oldRouteReleased = number(event, @"old_route_released") == 1;
    } else {
        result.epoch = number(event, @"stream_epoch");
    }
    if (kind == K::progress) {
        result.frames = number(event, @"frames");
        result.layoutError = number(event, @"layout_errors") != 0;
    }
    if (kind == K::progress || kind == K::sourceObserved) {
        NSDictionary *source = event[@"source_activity"];
        if (kind == K::sourceObserved && !source) throw std::runtime_error("Missing standby source activity");
        if (source) {
            if (![source isKindOfClass:NSDictionary.class] ||
                ![@[@"idle", @"playing", @"unknown"] containsObject:source[@"state"] ?: NSNull.null])
                throw std::runtime_error("Invalid app source activity");
            const bool fresh = source[@"observation_age_us"] &&
                number(source, @"observation_age_us") <= hearlo::maximumSourceObservationAgeUs;
            result.sourceIdle = fresh && [source[@"state"] isEqual:@"idle"] &&
                number(source, @"playing_processes") == 0;
            result.sourcePlaying = fresh && [source[@"state"] isEqual:@"playing"] &&
                number(source, @"playing_processes") > 0;
            result.membershipBacklogged = [source[@"state"] isEqual:@"unknown"] &&
                [event[@"source_membership_backlogged"] isEqual:@YES];
        }
    }
    return result;
}

// Queries are isolated from the supervision queue and cannot block its timer.
NSDictionary *queryWorker(NSURL *worker, NSArray<NSString *> *arguments, NSString **failure) {
    NSTask *task = [NSTask new];
    NSPipe *output = [NSPipe pipe];
    task.executableURL = worker;
    task.arguments = arguments;
    task.standardInput = NSFileHandle.fileHandleWithNullDevice;
    task.standardOutput = output;
    task.standardError = NSFileHandle.fileHandleWithNullDevice;
    NSError *error = nil;
    if (![task launchAndReturnError:&error]) { *failure = error.localizedDescription; return nil; }
    const int fd = output.fileHandleForReading.fileDescriptor;
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);
    NSMutableData *data = [NSMutableData data];
    const auto deadline = now() + 2;
    bool ended = false;
    while (now() < deadline && data.length <= 65536) {
        char bytes[4096];
        const auto count = read(fd, bytes, sizeof(bytes));
        if (count > 0) [data appendBytes:bytes length:static_cast<NSUInteger>(count)];
        else if (count == 0) { ended = true; break; }
        else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) break;
        struct pollfd pending{fd, POLLIN, 0};
        poll(&pending, 1, 20);
    }
    if (!ended || task.running) {
        while (ended && task.running && now() < deadline) usleep(1000);
        if (task.running) kill(task.processIdentifier, SIGKILL);
    }
    [task waitUntilExit];
    [output.fileHandleForReading closeFile];
    if (!ended || data.length > 65536 || task.terminationStatus != 0) {
        *failure = @"Output device query failed or timed out";
        return nil;
    }
    NSDictionary *result = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    if (![result isKindOfClass:NSDictionary.class]) {
        *failure = @"Invalid output device query response";
        return nil;
    }
    return result;
}

NSData *queryOutputs(NSURL *worker, NSString **failure) {
    NSDictionary *result = queryWorker(worker, @[@"devices"], failure);
    if (!result) return json(@[]);
    if (![result[@"devices"] isKindOfClass:NSArray.class]) {
        *failure = @"Invalid output device list";
        return json(@[]);
    }
    NSMutableArray *devices = [NSMutableArray array];
    for (NSDictionary *device in result[@"devices"]) {
        if ([device[@"output_channels"] integerValue] == 2 && [device[@"input_channels"] integerValue] == 0 &&
            [device[@"uid"] isKindOfClass:NSString.class] &&
            ![device[@"uid"] hasPrefix:@"com.gravtice.hearlo."] && ![device[@"uid"] hasPrefix:@"com.hearlo."])
            [devices addObject:device];
    }
    return json(devices);
}
}

typedef NS_ENUM(NSUInteger, OutputSwitchPhase) { CheckingOutput, ReleasingOutput, StartingOutput, RestoringOutput };

@interface HearloOutputSwitch : NSObject
@property(copy) NSString *originalUID;
@property(copy) NSString *targetUID;
@property OutputSwitchPhase phase;
@property BOOL processing;
@property BOOL automatic;
@property uint32_t attempts;
@property double deadline;
@end
@implementation HearloOutputSwitch
@end

@implementation HearloBridgeController {
    NSURL *_workerURL;
    NSURL *_routeLockURL;
    NSObject *_restoring;
    BOOL _restoreAttempted;
    dispatch_queue_t _queue;
    NSTask *_task;
    NSPipe *_input, *_output;
    dispatch_source_t _readSource, _timer;
    NSMutableData *_pending;
    NSDictionary *_latest;
    NSDictionary *_controlStage;
    NSDictionary *_failureProgress;
    NSDictionary *_effectSample;
    BOOL _awaitingSampleSession;
    NSString *_phase, *_error, *_application, *_outputUID, *_preferredOutputUID;
    NSString *_notice, *_strength, *_model;
    HearloOutputSwitch *_switch;
    std::optional<hearlo::PlaybackWatchdog> _watchdog;
    hearlo::DetectorRecovery _recovery;
    IdleRecovery _idleRecovery;
    uint64_t _controlRevision, _controllerTimeoutCount, _idleRecoveryAttempts;
    BOOL _processing, _waiting, _queryActive, _stopRequested, _outputEnded;
    BOOL _outputLost, _routeConfirmed, _fallbackAttempted;
    double _lastAudio, _stopDeadline, _nextHeartbeat, _controllerDeadline;
    uint64_t _latestAtUs;
    uint64_t _nonzeroFrames;
    void (^_stopReply)(NSString *);
}

- (instancetype)initWithWorkerURL:(NSURL *)workerURL {
    return [self initWithWorkerURL:workerURL routeLockURL:nil];
}

- (instancetype)initWithWorkerURL:(NSURL *)workerURL routeLockURL:(NSURL *)lockURL {
    if ((self = [super init])) {
        _workerURL = workerURL;
        _routeLockURL = lockURL;
        _queue = dispatch_queue_create("com.gravtice.hearlo.bridge.control", DISPATCH_QUEUE_SERIAL);
        _phase = @"stopped";
        _application = _outputUID = _preferredOutputUID = @"";
        _latest = @{};
        _strength = @"gentle";
        _model = @"light";
    }
    return self;
}

- (void)restoreRouteData:(NSData *)data {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (self->_restoreAttempted || self->_task || self->_switch) return;
        self->_restoreAttempted = YES;
        if (!data) return;
        NSDictionary *route = data.length <= 8192 ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        if (![route isKindOfClass:NSDictionary.class] || ![route[@"schemaVersion"] isKindOfClass:NSNumber.class] ||
            CFGetTypeID((__bridge CFTypeRef)route[@"schemaVersion"]) == CFBooleanGetTypeID() ||
            ![route[@"schemaVersion"] isEqual:@1] || ![route[@"routingEnabled"] isKindOfClass:NSNumber.class] ||
            CFGetTypeID((__bridge CFTypeRef)route[@"routingEnabled"]) != CFBooleanGetTypeID() ||
            ![route[@"application"] isKindOfClass:NSString.class] || ![route[@"outputUID"] isKindOfClass:NSString.class]) {
            self->_phase = @"failed"; self->_error = @"Saved route settings are invalid";
            return;
        }
        if (![route[@"routingEnabled"] boolValue]) return;
        NSString *strength = route[@"strength"] ?: @"gentle";
        if (![@[@"gentle", @"strong", @"mute"] containsObject:strength]) {
            self->_phase = @"failed"; self->_error = @"Saved processing strength is invalid";
            return;
        }
        self->_strength = strength;
        NSString *model = route[@"model"] ?: @"light";
        if (![@[@"light", @"qwen-metal"] containsObject:model]) {
            self->_phase=@"failed"; self->_error=@"Saved detector model is invalid"; return;
        }
        self->_model=model;
        NSString *application = route[@"application"], *output = route[@"outputUID"];
        NSBundle *app = [NSBundle bundleWithPath:application.stringByResolvingSymlinksInPath];
        if (application.length > 4096 || ![application.pathExtension.lowercaseString isEqual:@"app"] ||
            !app.bundleIdentifier || !app.executableURL || !output.length || output.length > 1024 || !self->_routeLockURL) {
            self->_phase = @"failed"; self->_error = @"Saved application or output is unavailable";
            return;
        }
        NSObject *operation = [NSObject new];
        self->_restoring = operation;
        self->_phase = @"restoring";
        self->_application = app.bundlePath; self->_outputUID = self->_preferredOutputUID = output;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool {
            NSString *error = nil;
            NSDictionary *result = queryWorker(self->_workerURL, @[@"output-restore", @"--output", output], &error);
            NSString *target = result[@"output_uid"];
            NSNumber *fallback = result[@"used_fallback"];
            if (!error && (![result[@"event"] isEqual:@"output_restore"] ||
                ![result[@"state"] isEqual:@"accepted"] || ![result[@"audio_started"] isEqual:@NO] ||
                ![result[@"preferred_output_uid"] isEqual:output] ||
                ![target isKindOfClass:NSString.class] || !target.length || target.length > 1024 ||
                ![fallback isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)fallback) != CFBooleanGetTypeID() ||
                fallback.boolValue == [target isEqual:output])) error = @"Saved output readiness check failed";
            // Wait for the previous worker to release its lock; never open two routes.
            const double deadline = now() + 2;
            while (!error) {
                try { hearlo::RouteLock available(self->_routeLockURL.fileSystemRepresentation); break; }
                catch (const std::system_error& failure) {
                    if (failure.code().value() == EWOULDBLOCK && now() < deadline) { usleep(25000); continue; }
                    error = @(failure.what());
                } catch (const std::exception& failure) { error = @(failure.what()); }
            }
            dispatch_async(self->_queue, ^{ @autoreleasepool {
                if (self->_restoring != operation) return;
                self->_restoring = nil;
                if (error) { self->_phase = @"failed"; self->_error = error; return; }
                self->_notice = @"后台已重新启动，处理保持关闭。";
                self->_fallbackAttempted = fallback.boolValue;
                if (fallback.boolValue) {
                    HearloOutputSwitch *selection = [HearloOutputSwitch new];
                    selection.originalUID = output; selection.targetUID = target;
                    selection.automatic = YES; selection.phase = StartingOutput;
                    selection.deadline = now() + 2;
                    self->_switch = selection;
                }
                NSString *startError = [self startWorker:app.bundlePath outputUID:target processingEnabled:NO attempts:0 waitForSource:NO];
                if (startError && !self->_task) {
                    self->_switch = nil; self->_phase = @"failed"; self->_error = startError;
                }
            }});
        }});
    }});
}

- (void)readStateWithReply:(void (^)(NSData *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        // A late read may report the timeout, but cannot revive expired processing.
        [self expireControllerLease];
        if (self->_controllerDeadline) self->_controllerDeadline = now() + controllerLeaseSeconds;
        const char *recovery[] = {"idle", "waiting", "retrying", "exhausted"};
        const auto snapshotAtUs = hearlo::continuousMicroseconds();
        reply(json(@{@"phase":self->_phase, @"error":self->_error ?: NSNull.null,
            @"application":self->_application, @"output_uid":self->_outputUID,
            @"preferred_output_uid":self->_preferredOutputUID,
            @"processing_requested":@(self->_processing), @"waiting_for_source":@(self->_waiting),
            @"processing_strength":self->_strength, @"processing_model":self->_model,
            @"has_audio":@(self->_task && now() - self->_lastAudio < 1),
            @"worker_pid":self->_task ? @(self->_task.processIdentifier) : @0,
            @"recovery":@(recovery[static_cast<unsigned>(self->_recovery.phase())]),
            @"retry_attempts":@(self->_recovery.attempts()),
            @"controller_timeout_count":@(self->_controllerTimeoutCount),
            @"idle_recovery_attempts":@(self->_idleRecoveryAttempts),
            @"switching":@(self->_switch != nil), @"pending_output_uid":self->_switch.targetUID ?: @"",
            @"notice":self->_notice ?: NSNull.null,
            @"control_stage":self->_controlStage ?: NSNull.null,
            @"failure_progress":self->_failureProgress ?: NSNull.null,
            @"effect_sample":self->_effectSample ?: NSNull.null,
            @"resources":HearloProcessResources(), @"probe":self->_latest,
            @"snapshot_continuous_us":@(snapshotAtUs),
            @"probe_age_us":self->_latest.count ? @(snapshotAtUs - self->_latestAtUs) : NSNull.null}));
    }});
}

- (void)readOutputsWithReply:(void (^)(NSData *, NSString *))reply {
    dispatch_async(_queue, ^{
        if (self->_queryActive) { reply(json(@[]), @"An output query is already running"); return; }
        self->_queryActive = YES;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool {
            NSString *error = nil;
            NSData *outputs = queryOutputs(self->_workerURL, &error);
            dispatch_async(self->_queue, ^{ self->_queryActive = NO; reply(outputs, error); });
        }});
    });
}

- (void)failWorker:(NSString *)message {
    _controllerDeadline = 0;
    if (!_error) {
        _error = [message copy];
        if (_watchdog) {
            const char *phases[] = {"preparing", "activating", "running", "stopping"};
            // Freeze receive-side evidence before termination; later UI reads must not age it.
            _failureProgress = @{
                @"snapshot_age_us":_latest.count ? @(hearlo::continuousMicroseconds() - _latestAtUs) : NSNull.null,
                @"snapshot_event":_latest[@"event"] ?: @"none",
                @"stream_epoch":@(_watchdog->epoch()), @"frames":@(_watchdog->frames()),
                @"progressed":@(_watchdog->progressed()),
                @"watchdog_phase":_watchdog->waitingForSource() ? @"waiting_for_source" : @(phases[static_cast<unsigned>(_watchdog->phase())])};
        }
    }
    _phase = @"failed";
    _processing = NO;
    _recovery.cancel();
    if (_task.running) kill(_task.processIdentifier, SIGKILL);
}

- (void)callbackDeadlineExpired {
    // An idle report was verified when received. Missing later reports still
    // require releasing the old route even if its last source was quiet.
    if (_idleRecovery == IdleRecovery::available && !_stopRequested && !_switch &&
        _waiting && _watchdog->phase() == hearlo::WorkerPhase::running && _watchdog->frames() &&
        [_latest[@"event"] isEqual:@"progress"] && parseEvent(_latest).sourceIdle) {
        _idleRecovery = IdleRecovery::releasingWorker;
        ++_idleRecoveryAttempts;
        _phase = @"reconnecting";
        _stopDeadline = now() + .5;
        _recovery.cancel();
        if (_task.running) kill(_task.processIdentifier, SIGKILL);
        return;
    }
    [self failWorker:@"Audio callback progress deadline expired"];
}

- (BOOL)canControlWorker {
    return _task.running && !_stopRequested && !_error && _idleRecovery != IdleRecovery::releasingWorker;
}

- (NSString *)writeProcessing:(BOOL)enabled {
    if (![self canControlWorker] || (enabled && _watchdog->waitingForSource())) return @"Audio routing is not running";
    const char *command = enabled ? "resume\n" : "pause\n";
    const size_t size = enabled ? 7 : 6;
    if (write(_input.fileHandleForWriting.fileDescriptor, command, size) != static_cast<ssize_t>(size)) {
        [self failWorker:@"Processing control pipe is unavailable"];
        return _error;
    }
    _processing = enabled;
    ++_controlRevision;
    return nil;
}

- (void)setProcessingEnabled:(BOOL)enabled reply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (self->_switch) { reply(@"Wait for the output switch to finish"); return; }
        if (NSString *error = processingConfigurationError(enabled, self->_strength)) {
            [self pauseForControllerLoss]; reply(error); return;
        }
        NSString *error = [self writeProcessing:enabled];
        if (!error) {
            self->_controllerDeadline = (enabled || [@[@"preparing",@"capturing",@"ending"] containsObject:self->_effectSample[@"state"] ?: NSNull.null]) ? now() + controllerLeaseSeconds : 0;
            self->_recovery.reset(enabled, self->_controlRevision);
            if (enabled && [self->_notice isEqual:controllerTimeoutNotice]) self->_notice = nil;
        }
        reply(error);
    }});
}

- (void)setProcessingStrength:(NSString *)strength reply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (![@[@"gentle", @"strong", @"mute"] containsObject:strength] || self->_switch ||
            ![self canControlWorker] || self->_watchdog->waitingForSource()) {
            reply(@"Choose a processing strength while audio routing is running"); return;
        }
        if (NSString *error = processingConfigurationError(YES, strength)) {
            [self pauseForControllerLoss]; reply(error); return;
        }
        const char *command = [strength isEqual:@"mute"] ? "mute\n" : [strength isEqual:@"gentle"] ? "gentle\n" : "strong\n";
        const size_t length = [strength isEqual:@"mute"] ? 5 : 7;
        if (write(self->_input.fileHandleForWriting.fileDescriptor, command, length) != static_cast<ssize_t>(length)) {
            [self failWorker:@"Processing control pipe is unavailable"];
            reply(self->_error); return;
        }
        self->_strength = [strength copy];
        self->_processing = YES;
        ++self->_controlRevision;
        self->_controllerDeadline = now() + controllerLeaseSeconds;
        self->_recovery.reset(true, self->_controlRevision);
        if ([self->_notice isEqual:controllerTimeoutNotice]) self->_notice = nil;
        reply(nil);
    }});
}

- (void)setProcessingModel:(NSString *)model reply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (![@[@"light", @"qwen-metal"] containsObject:model] || self->_switch ||
            ![self canControlWorker] || self->_watchdog->waitingForSource()) {
            reply(@"Choose a model while audio routing is running"); return;
        }
#ifndef HEARLO_QWEN_METAL
        if ([model isEqual:@"qwen-metal"]) { reply(@"This build does not include Qwen Metal"); return; }
#endif
        const char *command = [model isEqual:@"qwen-metal"] ? "qwen\n" : "light\n";
        const auto length = strlen(command);
        if (write(self->_input.fileHandleForWriting.fileDescriptor, command, length) != (ssize_t)length) {
            [self failWorker:@"Processing control pipe is unavailable"]; reply(self->_error); return;
        }
        self->_model = [model copy];
        ++self->_controlRevision;
        self->_recovery.reset(self->_processing, self->_controlRevision);
        reply(nil);
    }});
}

- (void)setEffectSamplingEnabled:(BOOL)enabled reply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (![self canControlWorker] || self->_switch ||
            (enabled && ![self->_phase isEqual:@"running"])) {
            reply(@"请先接入应用，再开始效果采样。"); return;
        }
        if (enabled && [@[@"preparing",@"capturing",@"ending",@"saving"] containsObject:self->_effectSample[@"state"] ?: NSNull.null]) {
            reply(@"上一份效果采样尚未结束。"); return;
        }
        const char *command=enabled ? "sample\n" : "finish\n";
        if (write(self->_input.fileHandleForWriting.fileDescriptor,command,7)!=7) {
            reply(@"无法发送效果采样指令。"); return;
        }
        if (enabled) self->_controllerDeadline=now()+controllerLeaseSeconds;
        if (enabled) {
            self->_awaitingSampleSession=YES;
            self->_effectSample=@{@"state":@"preparing",@"frames":@0,
                @"session_id":self->_effectSample[@"session_id"] ?: NSNull.null};
        }
        reply(nil);
    }});
}

- (void)markEffectSampleWithReply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (![self canControlWorker] ||
            ![self->_effectSample[@"state"] isEqual:@"capturing"]) {
            reply(@"请先开启诊断录音。");return;
        }
        if(write(self->_input.fileHandleForWriting.fileDescriptor,"mark\n",5)!=5) {
            reply(@"无法标记问题，请停止录音后导出。");return;
        }
        reply(nil);
    }});
}

- (void)pauseForControllerLoss {
    if ([self canControlWorker] &&
        [@[@"preparing",@"capturing",@"ending"] containsObject:_effectSample[@"state"] ?: NSNull.null])
        (void)write(_input.fileHandleForWriting.fileDescriptor,"finish\n",7);
    _controllerDeadline = 0;
    if (_switch.phase == CheckingOutput && !_switch.automatic) _switch = nil;
    else _switch.processing = NO;
    _recovery.cancel();
    _processing = NO;
    if ([self canControlWorker]) [self writeProcessing:NO];
}

- (void)expireControllerLease {
    if (!_controllerDeadline || now() < _controllerDeadline) return;
    ++_controllerTimeoutCount;
    [self pauseForControllerLoss];
    _notice = controllerTimeoutNotice;
}

- (void)controllerDisconnected {
    dispatch_async(_queue, ^{ @autoreleasepool { [self pauseForControllerLoss]; }});
}

- (void)consumeEvent:(NSDictionary *)event {
    if ([event[@"event"] isEqual:@"effect_sample"]) {
        NSDictionary *value=event[@"sample"];
        if ([value isKindOfClass:NSDictionary.class] && _awaitingSampleSession &&
            [value[@"session_id"] isEqual:_effectSample[@"session_id"]]) return;
        if ([value isKindOfClass:NSDictionary.class] &&
            [@[@"preparing",@"capturing",@"ending",@"saving",@"ready",@"failed"] containsObject:value[@"state"] ?: NSNull.null] &&
            [value[@"session_id"] isKindOfClass:NSString.class] && [[NSUUID alloc] initWithUUIDString:value[@"session_id"]] &&
            [value[@"frames"] isKindOfClass:NSNumber.class] && [value[@"frames"] unsignedLongLongValue]<=960000) {
            NSMutableDictionary *sample=[@{@"state":value[@"state"],@"session_id":value[@"session_id"],@"frames":value[@"frames"],
                @"error":[value[@"error"] isKindOfClass:NSString.class]?value[@"error"]:NSNull.null} mutableCopy];
            for(NSString *key in @[@"retained_frames",@"retained_segments",@"retained_bytes",@"cache_limit_bytes",@"minimum_free_bytes",@"evicted_segments",@"marker_count",@"segment_seconds"])
                if([value[key] isKindOfClass:NSNumber.class])sample[key]=value[key];
            _effectSample=sample;_awaitingSampleSession=NO;
            if(!self->_processing && [@[@"ready",@"failed"] containsObject:value[@"state"]]) self->_controllerDeadline=0;
        }
        return; // Sampling status must never keep an unhealthy audio route alive.
    }
    if ([event[@"event"] isEqual:@"error"]) {
        NSString *message = event[@"message"];
        _outputLost = [event[@"code"] isEqual:@"output_unavailable"];
        [self failWorker:[message isKindOfClass:NSString.class] ? message : @"Audio worker failed"];
        return;
    }
    const auto receivedAtUs = hearlo::continuousMicroseconds();
    event = sourceActivityAtReceipt(event, receivedAtUs);
    const auto parsed = parseEvent(event);
    const auto receivedAt = now();
    if (_watchdog->expired(receivedAt)) {
        [self callbackDeadlineExpired];
        return;
    }
    _watchdog->observe(parsed, receivedAt);
    if (parsed.kind == hearlo::WorkerEventKind::controlStage) {
        // Stage notifications never replace the audio snapshot or renew its deadline.
        _controlStage = @{@"stage":event[@"stage"], @"stream_epoch":@(parsed.epoch)};
    } else if (parsed.kind == hearlo::WorkerEventKind::membership) {
        _waiting = number(event, @"waiting_for_source") != 0;
    } else if (parsed.kind == hearlo::WorkerEventKind::sourceObserved) {
        _latest = event;
        _latestAtUs = receivedAtUs;
        if (!_stopRequested && parsed.sourcePlaying) _phase = @"starting";
        if (!_stopRequested && !parsed.sourcePlaying) _phase = @"waiting_for_source";
    } else if (parsed.kind == hearlo::WorkerEventKind::progress) {
        if (_switch && _switch.phase >= StartingOutput && now() >= _switch.deadline) {
            [self failWorker:@"Output switch deadline expired"];
            return;
        }
        const auto nonzero = number(event, @"nonzero_input_frames");
        if (nonzero > _nonzeroFrames) {
            _lastAudio = now();
            // A later stop may recover once as well, after live audio resumes.
            if (_idleRecovery == IdleRecovery::attempted && parsed.sourcePlaying)
                _idleRecovery = IdleRecovery::available;
        }
        _nonzeroFrames = nonzero;
        _latest = event;
        _latestAtUs = receivedAtUs;
        if (event[@"source_activity"]) _waiting = parsed.sourceIdle;
        if (!_stopRequested && (parsed.frames || parsed.sourceIdle)) {
            _phase = @"running";
            _routeConfirmed = YES;
        }
        if (!_stopRequested && !_error && (parsed.frames || parsed.sourceIdle) &&
            (_switch.phase == StartingOutput || _switch.phase == RestoringOutput)) {
            _outputUID = _switch.phase == StartingOutput ? _switch.targetUID : _switch.originalUID;
            _notice = _switch.automatic ? @"首选输出不可用，正在使用系统默认输出，处理保持关闭。" :
                _switch.phase == RestoringOutput ? @"切换失败，已恢复原输出。" : nil;
            if (!_switch.automatic && _switch.phase == StartingOutput) {
                _preferredOutputUID = _outputUID;
                _fallbackAttempted = NO;
            }
            _switch = nil;
        }
        NSDictionary *detector = event[@"analysis"][@"detector"];
        if ([detector isKindOfClass:NSDictionary.class])
            _recovery.observe(number(detector, @"applied_control_revision"),
                [detector[@"state"] isEqual:@"failed"],
                [detector[@"state"] isEqual:@"ready"] || [detector[@"state"] isEqual:@"idle"], now());
    } else if (parsed.kind == hearlo::WorkerEventKind::finished || parsed.kind == hearlo::WorkerEventKind::prepared) {
        _latest = event;
        _latestAtUs = receivedAtUs;
    } else if (parsed.kind == hearlo::WorkerEventKind::rebuilt) {
        _controlStage = nil;
        _phase = @"starting";
        _nonzeroFrames = 0;
        _lastAudio = 0;
    }
}

- (void)readWorker {
    if (!_task || !_output || !_watchdog || _outputEnded || _idleRecovery == IdleRecovery::releasingWorker) return;
    char bytes[8192];
    const auto count = read(_output.fileHandleForReading.fileDescriptor, bytes, sizeof(bytes));
    if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) return;
    if (count < 0) { [self failWorker:@"Audio worker diagnostics are unavailable"]; return; }
    if (!count) {
        _outputEnded = YES;
        if (_readSource) { dispatch_source_cancel(_readSource); _readSource = nil; }
        return;
    }
    [_pending appendBytes:bytes length:static_cast<NSUInteger>(count)];
    if (_pending.length > 65536) { [self failWorker:@"Audio worker event exceeded its size limit"]; return; }
    try {
        while (_pending.length) {
            const char *start = static_cast<const char *>(_pending.bytes);
            const char *newline = static_cast<const char *>(memchr(start, '\n', _pending.length));
            if (!newline) break;
            const auto length = static_cast<NSUInteger>(newline - start);
            NSData *line = [_pending subdataWithRange:NSMakeRange(0, length)];
            [_pending replaceBytesInRange:NSMakeRange(0, length + 1) withBytes:nullptr length:0];
            NSDictionary *event = [NSJSONSerialization JSONObjectWithData:line options:0 error:nil];
            if (![event isKindOfClass:NSDictionary.class]) throw std::runtime_error("Malformed audio worker event");
            [self consumeEvent:event];
            if (_error || _idleRecovery == IdleRecovery::releasingWorker) break;
        }
    } catch (const std::exception& error) {
        [self failWorker:@(error.what())];
    }
}

- (void)workerExited:(NSTask *)task {
    if (task != _task) return;
    if (task.terminationReason == NSTaskTerminationReasonExit &&
        task.terminationStatus == hearlo::ControlHeartbeat::exitStatus &&
        (!_error || [_error isEqual:@"Audio callback progress deadline expired"])) {
        [self failWorker:@"Audio supervisor heartbeat expired"];
        _error = @"Audio supervisor heartbeat expired";
    }
    // Drain the last bounded diagnostics block before closing the read end.
    if (!_error && !_outputEnded) [self readWorker];
    const bool retryIdleRoute = _idleRecovery == IdleRecovery::releasingWorker && !_stopRequested && !_error;
    const bool retryProcessing = _processing;
    if (_idleRecovery == IdleRecovery::releasingWorker) _idleRecovery = IdleRecovery::attempted;
    if ([@[@"preparing",@"capturing",@"ending",@"saving"] containsObject:_effectSample[@"state"] ?: NSNull.null])
    {
        NSMutableDictionary *sample=[_effectSample mutableCopy];
        sample[@"state"]=@"failed";sample[@"error"]=@"声音接入结束，诊断录音未完整保存。";_effectSample=sample;
    }
    if (_readSource) { dispatch_source_cancel(_readSource); _readSource = nil; }
    else if (!_outputEnded) [_output.fileHandleForReading closeFile];
    if (_timer) { dispatch_source_cancel(_timer); _timer = nil; }
    [_input.fileHandleForWriting closeFile];
    if (!retryIdleRoute && !_stopRequested && !_error)
        _error = [NSString stringWithFormat:@"Audio worker exited unexpectedly (%d)", task.terminationStatus];
    _phase = _error ? @"failed" : @"stopped";
    _processing = NO;
    _recovery.cancel();
    _task = nil; _input = nil; _output = nil; _pending = nil;
    _watchdog.reset();
    if (_stopReply) {
        void (^reply)(NSString *) = _stopReply;
        _stopReply = nil;
        reply(_error);
    } else if (retryIdleRoute) {
        if (NSString *error = [self startWorker:_application outputUID:_outputUID
                                processingEnabled:retryProcessing attempts:_recovery.attempts() waitForSource:YES]) {
            _error = error;
            _phase = @"failed";
        }
    } else if (_switch) {
        if (!_switch.automatic && _switch.phase == StartingOutput && now() < _switch.deadline) {
            _switch.phase = RestoringOutput;
            NSString *error = [self startWorker:_application outputUID:_switch.originalUID
                processingEnabled:_switch.processing attempts:_switch.attempts waitForSource:NO];
            if (error && !_task) { _switch = nil; _notice = @"输出切换及恢复失败，声音接入已停止。"; }
        } else {
            const BOOL automatic = _switch.automatic;
            _switch = nil;
            _notice = automatic ? @"备用输出未能恢复，声音接入已停止。请重新选择输出。" : @"输出切换未完成，声音接入已停止。";
        }
    } else if (_outputLost && _routeConfirmed && !_stopRequested) {
        if (!_fallbackAttempted) [self beginOutputFallback];
        else _notice = @"备用输出再次不可用，声音接入已停止。请重新选择输出。";
    }
    if (!_task && !_switch) _controllerDeadline = 0;
}

- (void)beginOutputFallback {
    // Only a previously working route with a typed output-loss error may recover.
    // The old process has exited; one attempt lasts at most 2s query + 2s startup.
    _fallbackAttempted = YES;
    HearloOutputSwitch *operation = [HearloOutputSwitch new];
    operation.originalUID = _outputUID;
    operation.phase = CheckingOutput;
    operation.automatic = YES;
    operation.attempts = _recovery.attempts();
    _switch = operation;
    _phase = @"reconnecting";
    _notice = @"输出已断开，正在检查系统默认输出。";
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool {
        NSString *error = nil;
        NSDictionary *result = queryWorker(self->_workerURL, @[@"output-fallback", @"--output", operation.originalUID], &error);
        NSString *target = result[@"output_uid"];
        const bool valid = !error && [result[@"event"] isEqual:@"output_fallback"] &&
            [result[@"state"] isEqual:@"accepted"] && [result[@"audio_started"] isEqual:@NO] &&
            [result[@"unavailable_uid"] isEqual:operation.originalUID] &&
            [target isKindOfClass:NSString.class] && target.length && target.length <= 1024 &&
            ![target isEqual:operation.originalUID];
        dispatch_async(self->_queue, ^{ @autoreleasepool {
            if (self->_switch != operation) return;
            if (!valid) {
                self->_switch = nil;
                self->_phase = @"failed";
                self->_notice = @"没有可用的备用输出，声音接入已停止。请重新选择输出。";
                return;
            }
            operation.targetUID = target;
            operation.phase = StartingOutput;
            operation.deadline = now() + 2;
            NSString *startError = [self startWorker:self->_application outputUID:target processingEnabled:NO attempts:operation.attempts waitForSource:NO];
            if (startError && !self->_task) {
                self->_switch = nil;
                self->_notice = @"备用输出未能恢复，声音接入已停止。请重新选择输出。";
            }
        }});
    }});
}

- (void)switchOutputUID:(NSString *)outputUID reply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (self->_switch || self->_stopRequested || self->_error || ![self->_phase isEqual:@"running"] ||
            !self->_task.running || !outputUID.length || outputUID.length > 1024) {
            reply(@"Choose an output while audio routing is running"); return;
        }
        if ([outputUID isEqual:self->_outputUID]) {
            self->_preferredOutputUID = [outputUID copy];
            self->_fallbackAttempted = NO;
            self->_notice = nil;
            reply(nil); return;
        }
        HearloOutputSwitch *operation = [HearloOutputSwitch new];
        operation.originalUID = self->_outputUID;
        operation.targetUID = outputUID;
        operation.phase = CheckingOutput;
        self->_switch = operation;
        self->_notice = nil;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool {
            NSString *error = nil;
            NSDictionary *result = queryWorker(self->_workerURL, @[@"output-ready", @"--output", operation.targetUID], &error);
            const bool valid = !error && [result[@"event"] isEqual:@"output_readiness"] &&
                [result[@"state"] isEqual:@"accepted"] && [result[@"audio_started"] isEqual:@NO] &&
                [result[@"output_uid"] isEqual:operation.targetUID];
            dispatch_async(self->_queue, ^{ @autoreleasepool {
                if (self->_switch != operation) return;
                if (!valid) {
                    self->_notice = @"所选输出暂不可用，继续使用原输出。";
                    self->_switch = nil;
                    return;
                }
                operation.processing = self->_processing;
                operation.attempts = self->_recovery.attempts();
                operation.phase = ReleasingOutput;
                operation.deadline = now() + 2;
                [self stopWorkerWithReply:^(NSString *stopError) {
                    if (self->_switch != operation) return;
                    if (stopError) {
                        self->_notice = @"旧输出未正常停止，已结束声音接入。";
                        self->_switch = nil;
                        return;
                    }
                    operation.phase = StartingOutput;
                    NSString *startError = [self startWorker:self->_application outputUID:operation.targetUID
                        processingEnabled:operation.processing attempts:operation.attempts waitForSource:NO];
                    if (startError && !self->_task) {
                        operation.phase = RestoringOutput;
                        NSString *restoreError = [self startWorker:self->_application outputUID:operation.originalUID
                            processingEnabled:operation.processing attempts:operation.attempts waitForSource:NO];
                        if (restoreError && !self->_task) {
                            self->_switch = nil;
                            self->_notice = @"输出切换及恢复失败，声音接入已停止。";
                        }
                    }
                }];
            }});
        }});
        reply(nil);
    }});
}

- (void)startApplication:(NSString *)applicationPath outputUID:(NSString *)outputUID
      processingEnabled:(BOOL)enabled strength:(NSString *)strength reply:(void (^)(NSString *))reply {
    [self startApplication:applicationPath outputUID:outputUID processingEnabled:enabled strength:strength model:@"light" reply:reply];
}

- (void)startApplication:(NSString *)applicationPath outputUID:(NSString *)outputUID
      processingEnabled:(BOOL)enabled strength:(NSString *)strength model:(NSString *)model reply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        if (self->_task || self->_switch || self->_restoring) { reply(@"Stop the current route before starting another application"); return; }
        if (![@[@"gentle", @"strong", @"mute"] containsObject:strength]) { reply(@"Invalid processing strength"); return; }
        if (NSString *error = processingConfigurationError(enabled, strength)) {
            [self pauseForControllerLoss]; reply(error); return;
        }
        if (![@[@"light", @"qwen-metal"] containsObject:model]) { reply(@"Invalid detector model"); return; }
#ifndef HEARLO_QWEN_METAL
        if ([model isEqual:@"qwen-metal"]) { reply(@"This build does not include Qwen Metal"); return; }
#endif
        self->_model = [model copy];
        self->_strength = [strength copy];
        self->_restoreAttempted = YES;
        self->_fallbackAttempted = NO;
        self->_idleRecovery = IdleRecovery::available;
        self->_idleRecoveryAttempts = 0;
        self->_notice = nil;
        self->_controllerDeadline = enabled ? now() + controllerLeaseSeconds : 0;
        NSString *error = [self startWorker:applicationPath outputUID:outputUID processingEnabled:enabled attempts:0 waitForSource:NO];
        if (error) self->_controllerDeadline = 0;
        if (!error) self->_preferredOutputUID = [outputUID copy];
        reply(error);
    }});
}

// Called only on the supervision queue, after the preceding worker has exited.
- (NSString *)startWorker:(NSString *)applicationPath outputUID:(NSString *)outputUID
       processingEnabled:(BOOL)enabled attempts:(uint32_t)attempts waitForSource:(BOOL)waitForSource {
    [self expireControllerLease];
    if (!_controllerDeadline) enabled = NO;
    if (!enabled) _controllerDeadline = 0;
    if (NSString *error = processingConfigurationError(enabled, _strength)) return error;
    NSBundle *app = [NSBundle bundleWithPath:applicationPath.stringByResolvingSymlinksInPath];
    if (![applicationPath.pathExtension.lowercaseString isEqual:@"app"] || !app.bundleIdentifier || !app.executableURL ||
        !outputUID.length || applicationPath.length > 4096 || outputUID.length > 1024) {
        return @"Choose an installed application and a physical output device";
    }
    _error = nil; _latest = @{}; _latestAtUs = 0; _controlStage = nil; _failureProgress = nil; _phase = @"starting";
    _awaitingSampleSession = NO;
    _application = app.bundlePath;
    if (!_switch) _outputUID = [outputUID copy];
    _processing = enabled; _waiting = YES; _stopRequested = NO;
    _outputLost = NO; _routeConfirmed = NO;
    _controlRevision = 1;
    _recovery.reset(enabled, 1, attempts);
    _lastAudio = 0; _nonzeroFrames = 0; _outputEnded = NO;
    _pending = [NSMutableData data];
    _input = [NSPipe pipe]; _output = [NSPipe pipe];
    NSTask *task = [NSTask new];
    task.executableURL = _workerURL;
    task.arguments = @[@"tap", @"--app", app.bundlePath, @"--output", outputUID,
        @"--seconds", @"0", @"--metrics-ms", @"100", @"--rebuilds", @"2",
        @"--acoustic-threshold", acousticThresholdArgument, @"--control-stdin", @"1", @"--control-heartbeat", @"1",
        @"--processing-strength", _strength, @"--detector-model", _model,
        @"--processing-enabled", enabled ? @"1" : @"0", @"--owner-pid", [@(getpid()) stringValue]];
    if (_routeLockURL) task.arguments = [task.arguments arrayByAddingObjectsFromArray:@[@"--route-lock", _routeLockURL.path]];
    if (waitForSource) task.arguments = [task.arguments arrayByAddingObjectsFromArray:@[@"--wait-for-source", @"1"]];
    task.standardInput = _input; task.standardOutput = _output;
    task.standardError = NSFileHandle.fileHandleWithNullDevice;
    __weak HearloBridgeController *weakSelf = self;
    task.terminationHandler = ^(NSTask *ended) {
        HearloBridgeController *strongSelf = weakSelf;
        if (strongSelf) dispatch_async(strongSelf->_queue, ^{ @autoreleasepool { [strongSelf workerExited:ended]; }});
    };
    NSError *error = nil;
    if (![task launchAndReturnError:&error]) {
        _phase = @"failed"; _error = error.localizedDescription;
        _processing = NO; _input = _output = nil;
        return _error;
    }
    _task = task;
    _nextHeartbeat = now();
    _watchdog.emplace(now(), 2, waitForSource);
    const int input = _input.fileHandleForWriting.fileDescriptor;
    const int output = _output.fileHandleForReading.fileDescriptor;
    if (fcntl(input, F_SETFL, fcntl(input, F_GETFL) | O_NONBLOCK) < 0 ||
        fcntl(output, F_SETFL, fcntl(output, F_GETFL) | O_NONBLOCK) < 0) {
        [self failWorker:@"Cannot configure audio worker pipes"]; return _error;
    }
    _readSource = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, static_cast<uintptr_t>(output), 0, _queue);
    NSFileHandle *readHandle = _output.fileHandleForReading;
    dispatch_source_set_cancel_handler(_readSource, ^{ [readHandle closeFile]; });
    dispatch_source_set_event_handler(_readSource, ^{ @autoreleasepool {
        HearloBridgeController *controller = weakSelf;
        if (controller && controller->_task == task) [controller readWorker];
    }});
    dispatch_resume(_readSource);
    _timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, _queue);
    dispatch_source_set_timer(_timer, dispatch_time(DISPATCH_TIME_NOW, 25000000), 25000000, 1000000);
    dispatch_source_set_event_handler(_timer, ^{ @autoreleasepool {
        HearloBridgeController *controller = weakSelf;
        if (!controller || controller->_task != task || controller->_error) return;
        if (controller->_idleRecovery == IdleRecovery::releasingWorker) {
            if (now() >= controller->_stopDeadline) [controller failWorker:@"Audio callback progress deadline expired"];
            return;
        }
        [controller expireControllerLease];
        if (controller->_error) return;
        if (controller->_switch && controller->_switch.phase >= ReleasingOutput && now() >= controller->_switch.deadline)
            [controller failWorker:@"Output switch deadline expired"];
        else if (controller->_watchdog->expired(now()) || (controller->_stopRequested && now() >= controller->_stopDeadline))
            [controller callbackDeadlineExpired];
        else if (!controller->_stopRequested && controller->_watchdog->phase() == hearlo::WorkerPhase::running &&
                 controller->_recovery.due(now())) {
            if (![controller writeProcessing:YES]) controller->_recovery.sent(controller->_controlRevision);
        }
        if (!controller->_error && !controller->_stopRequested && controller->_idleRecovery != IdleRecovery::releasingWorker &&
            now() >= controller->_nextHeartbeat) {
            controller->_nextHeartbeat = now() + .1;
            if (write(controller->_input.fileHandleForWriting.fileDescriptor, "ping\n", 5) != 5)
                [controller failWorker:@"Processing control pipe is unavailable"];
        }
    }});
    dispatch_resume(_timer);
    return nil;
}

- (void)stopWithReply:(void (^)(NSString *))reply {
    dispatch_async(_queue, ^{ @autoreleasepool {
        self->_controllerDeadline = 0;
        self->_notice = nil;
        self->_restoreAttempted = YES;
        if (self->_restoring) { self->_restoring = nil; self->_phase = @"stopped"; }
        // Replace only an internal handoff continuation; keep the original stop deadline.
        if (self->_switch.phase == ReleasingOutput) {
            self->_switch = nil;
            self->_stopReply = [reply copy];
            return;
        }
        if (!self->_task) { self->_phase = @"stopped"; self->_error = nil; }
        self->_switch = nil;
        [self stopWorkerWithReply:reply];
    }});
}

- (void)stopWorkerWithReply:(void (^)(NSString *))reply {
    if (!_task) { reply(nil); return; }
    if (_stopReply) { reply(@"Audio route is already stopping"); return; }
    _stopRequested = YES;
    _recovery.cancel();
    _stopDeadline = now() + .5;
    _stopReply = [reply copy];
    _phase = @"stopping";
    if (_task.running) [_task terminate];
}

- (void)dealloc {
    if (_timer) dispatch_source_cancel(_timer);
    if (_readSource) dispatch_source_cancel(_readSource);
    if (_task.running) kill(_task.processIdentifier, SIGKILL);
}
@end
