#import "BridgeController.h"
#include <chrono>
#include <csignal>
#include <functional>
#include <libproc.h>
#include <array>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {
using ErrorReply = void (^)(NSString *);
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void require(bool condition, const char *message) { if (!condition) throw std::runtime_error(message); }
NSString *action(void (^operation)(ErrorReply)) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSString *failure = nil;
    operation(^(NSString *error) { failure = error; dispatch_semaphore_signal(done); });
    require(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3000000000)) == 0, "Controller action reply timed out");
    return failure;
}
NSDictionary *state(HearloBridgeController *controller) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSData *data = nil;
    [controller readStateWithReply:^(NSData *value) { data = value; dispatch_semaphore_signal(done); }];
    require(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 1000000000)) == 0, "Controller state reply timed out");
    NSDictionary *value = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    require([value isKindOfClass:NSDictionary.class], "Controller state is not JSON");
    return value;
}
NSDictionary *wait(HearloBridgeController *controller, NSMutableArray *trace,
                   const std::function<bool(NSDictionary *)>& predicate, double timeout = 3) {
    const auto deadline = now() + timeout;
    while (now() < deadline) {
        @autoreleasepool {
            NSDictionary *value = state(controller);
            [trace addObject:@{@"observed_seconds":@(now()), @"state":value}];
            if (predicate(value)) return value;
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    throw std::runtime_error("Expected controller state was not observed");
}
bool healthy(NSDictionary *s) {
    return [s[@"phase"] isEqual:@"running"] && [s[@"probe"][@"frames"] unsignedLongLongValue] > 48000 &&
        [s[@"probe"][@"nonzero_output_frames"] unsignedLongLongValue] > 0;
}
void stop(HearloBridgeController *controller) {
    NSString *error = action(^(ErrorReply reply) { [controller stopWithReply:reply]; });
    require(!error, "Controller could not stop its worker cleanly");
    NSDictionary *stopped = state(controller);
    require([stopped[@"worker_pid"] intValue] == 0 && [stopped[@"phase"] isEqual:@"stopped"], "Stop reply must follow worker exit");
}

pid_t detectorPID(NSString *path) {
    std::array<pid_t, 8192> pids{};
    const int count = proc_listallpids(pids.data(), static_cast<int>(sizeof(pids)));
    require(count > 0 && count < static_cast<int>(pids.size()), "Could not enumerate owned detector process");
    pid_t result = 0;
    for (int index = 0; index < count; ++index) {
        char executable[PROC_PIDPATHINFO_MAXSIZE]{};
        if (proc_pidpath(pids[index], executable, sizeof(executable)) <= 0 ||
            std::strcmp(executable, path.fileSystemRepresentation) != 0) continue;
        require(result == 0, "Multiple processes use this test's detector executable");
        result = pids[index];
    }
    return result;
}

void switchTrial(HearloBridgeController *controller, NSMutableArray *trace, NSMutableDictionary *report,
                 NSString *scenario, pid_t worker, NSString *target) {
    const bool stopping = [scenario hasPrefix:@"switch_stop_"];
    const bool disconnect = [scenario hasPrefix:@"switch_disconnect_"];
    if (disconnect || [scenario isEqual:@"switch_budget"] || [scenario isEqual:@"switch_processing"]) {
        require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; }), "Enable before switch failed");
        report[@"enabled"] = wait(controller, trace, [scenario](NSDictionary *s) {
            return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"] &&
                (![scenario isEqual:@"switch_budget"] || [s[@"retry_attempts"] intValue] == 1);
        }, 10);
    }
    const double sent = now();
    require(!action(^(ErrorReply reply) { [controller switchOutputUID:target reply:reply]; }), "Switch request was rejected");
    if ([target isEqual:@"TestOutput"])
        require(action(^(ErrorReply reply) { [controller switchOutputUID:@"duplicate" reply:reply]; }) != nil,
                "A second overlapping switch must be rejected");
    if (stopping || disconnect) {
        NSDictionary *transition = wait(controller, trace, [scenario, worker](NSDictionary *s) {
            if (![s[@"switching"] boolValue]) return false;
            if ([scenario hasSuffix:@"check"]) return [s[@"phase"] isEqual:@"running"];
            if ([scenario hasSuffix:@"release"] || [scenario hasSuffix:@"stall"]) return [s[@"phase"] isEqual:@"stopping"];
            return [s[@"phase"] isEqual:@"starting"] && [s[@"worker_pid"] intValue] != worker;
        });
        report[@"transition"] = transition;
        if (stopping) {
            NSString *error = action(^(ErrorReply reply) { [controller stopWithReply:reply]; });
            require([scenario hasSuffix:@"stall"] ? error != nil : error == nil, "Unexpected stop result during switch");
        } else [controller controllerDisconnected];
    }
    NSDictionary *settled = wait(controller, trace, [stopping](NSDictionary *s) {
        return ![s[@"switching"] boolValue] && (stopping ? [s[@"worker_pid"] intValue] == 0 :
            ([s[@"phase"] isEqual:@"running"] || ([s[@"phase"] isEqual:@"failed"] && [s[@"worker_pid"] intValue] == 0)));
    }, 4);
    report[@"settled"] = settled;
    report[@"settled_observed_ms"] = @((now() - sent) * 1000);
    const bool failed = [scenario isEqual:@"switch_restore_fail"] || [scenario isEqual:@"switch_deadline"] ||
                        [scenario isEqual:@"switch_stop_stall"];
    const bool original = [scenario isEqual:@"switch_reject"] || [scenario isEqual:@"switch_query_hang"] ||
        [scenario isEqual:@"switch_bad_response"] || [scenario isEqual:@"switch_rollback"] ||
        [scenario isEqual:@"switch_disconnect_check"];
    if (failed || stopping) {
        require([settled[@"worker_pid"] intValue] == 0 &&
                [settled[@"phase"] isEqual:failed ? @"failed" : @"stopped"], "Failed or cancelled switch must release its worker");
        require([report[@"settled_observed_ms"] doubleValue] < 2700, "Switch/cancellation exceeded the bounded handoff deadline");
        std::this_thread::sleep_for(std::chrono::milliseconds(2300));
        require([state(controller)[@"worker_pid"] intValue] == 0, "Late query completion restarted cancelled routing");
    } else {
        require([settled[@"output_uid"] isEqual:original ? @"BuiltInSpeakerDevice" : target], "Switch reported the wrong committed output");
        const auto frames = [settled[@"probe"][@"frames"] unsignedLongLongValue];
        report[@"continued"] = wait(controller, trace, [frames, disconnect](NSDictionary *s) {
            return [s[@"probe"][@"frames"] unsignedLongLongValue] >= frames + 48000 &&
                (!disconnect || [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"disabled"]);
        }, 4);
        if (original && ![scenario isEqual:@"switch_rollback"])
            require([settled[@"worker_pid"] intValue] == worker, "Rejected or cancelled preflight replaced the active worker");
        else require([settled[@"worker_pid"] intValue] != worker, "Successful handoff did not replace its worker");
        if (disconnect) require(![report[@"continued"][@"processing_requested"] boolValue], "Disconnect must keep processing disabled");
        if ([scenario isEqual:@"switch_budget"])
            require([settled[@"retry_attempts"] intValue] == 1, "Output handoff replenished the detector retry budget");
        if ([scenario isEqual:@"switch_processing"])
            report[@"processing_after_switch"] = wait(controller, trace, [](NSDictionary *s) {
                return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"] &&
                    [s[@"probe"][@"playback"][@"detection"][@"accepted"] unsignedLongLongValue] > 0;
            }, 12);
        if ([scenario isEqual:@"switch_roundtrip"]) {
            const pid_t middle = [settled[@"worker_pid"] intValue];
            require(!action(^(ErrorReply reply) { [controller switchOutputUID:@"BuiltInSpeakerDevice" reply:reply]; }),
                    "Return switch was rejected");
            report[@"returned"] = wait(controller, trace, [middle](NSDictionary *s) {
                return ![s[@"switching"] boolValue] && [s[@"output_uid"] isEqual:@"BuiltInSpeakerDevice"] &&
                    [s[@"worker_pid"] intValue] != middle && healthy(s);
            }, 4);
        }
    }
}

void fallbackTrial(HearloBridgeController *controller, NSMutableArray *trace, NSMutableDictionary *report,
                   NSString *scenario, pid_t worker, NSString *trigger) {
    if ([scenario isEqual:@"fallback_processing"]) {
        require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; }), "Enable before loss failed");
        report[@"enabled"] = wait(controller, trace, [](NSDictionary *s) {
            return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"];
        }, 12);
    }
    const auto sent = now();
    require([NSData.data writeToFile:trigger atomically:YES], "Cannot request owned output loss");
    const bool stopping = [scenario hasPrefix:@"fallback_stop_"];
    if (stopping || [scenario isEqual:@"fallback_disconnect"]) {
        report[@"transition"] = wait(controller, trace, [scenario](NSDictionary *s) {
            return [s[@"switching"] boolValue] && [s[@"phase"] isEqual:
                [scenario isEqual:@"fallback_stop_start"] ? @"starting" : @"reconnecting"];
        });
        if (stopping) {
            if ([scenario isEqual:@"fallback_stop_start"]) {
                NSString *ready = [[trigger stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"cancel-ready"];
                const auto limit = now() + 2;
                while (![NSFileManager.defaultManager fileExistsAtPath:ready] && now() < limit)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                require([NSFileManager.defaultManager fileExistsAtPath:ready], "Fallback did not reach cancellable startup");
            }
            report[@"stop_requested_at"] = @(now());
            NSString *stopError = action(^(ErrorReply reply) { [controller stopWithReply:reply]; });
            report[@"stop_replied_at"] = @(now());
            report[@"stop_error"] = stopError ?: NSNull.null;
            report[@"after_stop"] = state(controller);
            require(!stopError, "Cancel fallback failed");
        }
        else [controller controllerDisconnected];
    }
    NSDictionary *settled = wait(controller, trace, [worker](NSDictionary *s) {
        return ![s[@"switching"] boolValue] &&
            (([s[@"phase"] isEqual:@"running"] && [s[@"worker_pid"] intValue] != worker) ||
             (![s[@"worker_pid"] intValue] && ([s[@"phase"] isEqual:@"failed"] || [s[@"phase"] isEqual:@"stopped"])));
    }, 4.5);
    report[@"settled"] = settled;
    report[@"settled_observed_ms"] = @((now() - sent) * 1000);
    const bool success = [@[@"fallback_success", @"fallback_idle", @"fallback_processing", @"fallback_disconnect", @"fallback_repeat", @"fallback_pin"] containsObject:scenario];
    if (success) {
        require([settled[@"phase"] isEqual:@"running"] && ![settled[@"processing_requested"] boolValue], "Fallback must run original audio");
        require(![settled[@"output_uid"] isEqual:report[@"initial"][@"output_uid"]], "Fallback kept the lost output");
        require([settled[@"preferred_output_uid"] isEqual:report[@"initial"][@"preferred_output_uid"]], "Automatic fallback changed the preference");
        const auto frames = [settled[@"probe"][@"frames"] unsignedLongLongValue];
        report[@"continued"] = wait(controller, trace, [frames](NSDictionary *s) {
            return [s[@"probe"][@"frames"] unsignedLongLongValue] >= frames + 48000;
        });
        require([report[@"continued"][@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"disabled"] &&
                [report[@"continued"][@"probe"][@"analysis"][@"detector"][@"requests"] unsignedLongLongValue] == 0,
                "Automatic fallback must not start inference");
        if ([scenario isEqual:@"fallback_pin"]) {
            require(!action(^(ErrorReply reply) { [controller switchOutputUID:settled[@"output_uid"] reply:reply]; }), "Pin current fallback failed");
            NSDictionary *pinned = state(controller);
            require([pinned[@"preferred_output_uid"] isEqual:settled[@"output_uid"]] &&
                    [pinned[@"worker_pid"] isEqual:settled[@"worker_pid"]], "Pinning must update preference without restarting audio");
            report[@"pinned"] = pinned;
        }
        if ([scenario isEqual:@"fallback_repeat"]) {
            require([NSData.data writeToFile:[trigger stringByAppendingString:@"-again"] atomically:YES], "Cannot inject second loss");
            report[@"second_failure"] = wait(controller, trace, [](NSDictionary *s) {
                return [s[@"phase"] isEqual:@"failed"] && [s[@"worker_pid"] intValue] == 0 && ![s[@"switching"] boolValue];
            });
        }
    } else {
        require([settled[@"worker_pid"] intValue] == 0 && [settled[@"phase"] isEqual:stopping ? @"stopped" : @"failed"],
                "Failed/cancelled fallback must stop routing");
        require([report[@"settled_observed_ms"] doubleValue] < 4400, "Fallback exceeded query/start deadlines");
        std::this_thread::sleep_for(std::chrono::milliseconds(2300));
        require([state(controller)[@"worker_pid"] intValue] == 0, "Late fallback restarted stopped routing");
    }
}

void recoveryTrial(HearloBridgeController *controller, NSMutableArray *trace, NSMutableDictionary *report,
                   NSString *scenario, NSString *servicePath, pid_t worker) {
    const bool cancel = [scenario isEqual:@"recover_cancel"];
    const bool hang = [scenario isEqual:@"recover_hang_exhaust"];
    const unsigned faults = [scenario isEqual:@"recover_exhaust"] ? 3 : 1;
    NSMutableArray *faultsReport = [NSMutableArray array];
    report[@"faults"] = faultsReport;
    pid_t suspended = 0;
    try {
        for (unsigned index = 0; index < faults; ++index) {
            const pid_t pid = detectorPID(servicePath);
            require(pid > 0, "No owned detector available for fault injection");
            const double sent = now();
            require(kill(pid, hang ? SIGSTOP : SIGKILL) == 0, "Could not signal owned detector");
            if (hang) suspended = pid;
            NSMutableDictionary *fault = [@{@"pid":@(pid), @"sent_seconds":@(sent)} mutableCopy];
            [faultsReport addObject:fault];
            NSDictionary *failed = wait(controller, trace, [](NSDictionary *s) {
                return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"failed"];
            }, 1);
            fault[@"failure"] = failed;
            fault[@"failure_observed_ms"] = @((now() - sent) * 1000);
            const auto accepted = [failed[@"probe"][@"playback"][@"detection"][@"accepted"] unsignedLongLongValue];
            if (cancel) {
                [controller controllerDisconnected];
                fault[@"cancelled"] = wait(controller, trace, [](NSDictionary *s) {
                    return ![s[@"processing_requested"] boolValue] && [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"disabled"];
                });
            } else {
                const bool exhaust = hang || index == 2;
                const NSUInteger first = trace.count;
                NSDictionary *settled = wait(controller, trace, [exhaust](NSDictionary *s) {
                    return exhaust ? [s[@"recovery"] isEqual:@"exhausted"] :
                        [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"];
                }, hang ? 32 : 13);
                fault[@"settled"] = settled;
                fault[@"settled_observed_ms"] = @((now() - sent) * 1000);
                require([settled[@"worker_pid"] intValue] == worker, "Detector recovery must preserve the audio worker");
                require([settled[@"retry_attempts"] unsignedIntValue] == (hang ? 2 : std::min(index + 1, 2u)), "Unexpected automatic retry count");
                for (NSUInteger cursor = first; cursor < trace.count; ++cursor) {
                    NSDictionary *s = trace[cursor][@"state"];
                    if (![s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"])
                        require([s[@"probe"][@"playback"][@"detection"][@"accepted"] unsignedLongLongValue] == accepted,
                                "Recovery preparation must not apply any new attenuation");
                }
                if (!exhaust) {
                    fault[@"new_detector_pid"] = @(detectorPID(servicePath));
                    require([fault[@"new_detector_pid"] intValue] > 0 && [fault[@"new_detector_pid"] intValue] != pid,
                            "A killed detector must be replaced by a new process");
                    fault[@"new_detection"] = wait(controller, trace, [accepted](NSDictionary *s) {
                        return [s[@"probe"][@"playback"][@"detection"][@"accepted"] unsignedLongLongValue] > accepted;
                    }, 6);
                }
            }
            if (cancel || hang || index == 2) {
                if (suspended) {
                    require(detectorPID(servicePath) == suspended && kill(suspended, SIGCONT) == 0, "Could not resume owned suspended detector for cleanup");
                    suspended = 0;
                }
                NSDictionary *before = state(controller);
                const auto frames = [before[@"probe"][@"frames"] unsignedLongLongValue];
                NSDictionary *after = wait(controller, trace, [frames](NSDictionary *s) {
                    return [s[@"probe"][@"frames"] unsignedLongLongValue] >= frames + 96000;
                }, 3);
                require([after[@"retry_attempts"] isEqual:before[@"retry_attempts"]] &&
                    [after[@"probe"][@"analysis"][@"detector"][@"requests"] isEqual:before[@"probe"][@"analysis"][@"detector"][@"requests"]] &&
                    [after[@"probe"][@"playback"][@"detection"][@"accepted"] unsignedLongLongValue] == accepted,
                    "Cancelled/exhausted recovery or a late reply must not restart processing");
                fault[@"stable_original"] = after;
                if (!cancel) {
                    NSString *error = action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; });
                    require(!error, "Manual retry was rejected after automatic attempts were exhausted");
                    fault[@"manual_retry"] = wait(controller, trace, [](NSDictionary *s) {
                        return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"] && [s[@"retry_attempts"] intValue] == 0;
                    }, 12);
                }
            }
        }
    } catch (...) {
        if (suspended && detectorPID(servicePath) == suspended) kill(suspended, SIGCONT);
        throw;
    }
}
}

void strengthTrial(HearloBridgeController *controller, NSMutableArray *trace,
                   NSMutableDictionary *report, pid_t worker) {
    uint64_t revision = 1;
    NSMutableArray *changes = [NSMutableArray array];
    for (NSString *strength in @[@"gentle", @"strong", @"mute", @"strong", @"gentle"]) {
        require(!action(^(ErrorReply reply) { [controller setProcessingStrength:strength reply:reply]; }),
                "Explicit strength selection was rejected");
        ++revision;
        NSDictionary *applied = wait(controller, trace, [strength, revision](NSDictionary *s) {
            NSDictionary *detector = s[@"probe"][@"analysis"][@"detector"];
            return [s[@"processing_requested"] boolValue] && [s[@"processing_strength"] isEqual:strength] &&
                [detector[@"state"] isEqual:@"ready"] && [detector[@"applied_strength"] isEqual:strength] &&
                [detector[@"applied_control_revision"] unsignedLongLongValue] == revision;
        }, 8);
        require([applied[@"worker_pid"] intValue] == worker && [applied[@"probe"][@"stream_epoch"] intValue] == 1,
                "Changing depth must retain the audio worker and route epoch");
        [changes addObject:applied];
    }
    require(action(^(ErrorReply reply) { [controller setProcessingStrength:@"invalid" reply:reply]; }) != nil,
            "Unknown strengths must be rejected");
    require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:NO reply:reply]; }), "Pause failed");
    NSDictionary *paused = wait(controller, trace, [revision](NSDictionary *s) {
        NSDictionary *detector = s[@"probe"][@"analysis"][@"detector"];
        return ![s[@"processing_requested"] boolValue] && [detector[@"state"] isEqual:@"disabled"] &&
            [detector[@"applied_control_revision"] unsignedLongLongValue] == revision + 1;
    });
    const auto frames = [paused[@"probe"][@"frames"] unsignedLongLongValue];
    NSDictionary *later = wait(controller, trace, [frames](NSDictionary *s) {
        return [s[@"probe"][@"frames"] unsignedLongLongValue] >= frames + 48000;
    });
    require([later[@"worker_pid"] intValue] == worker && [later[@"processing_strength"] isEqual:@"gentle"] &&
        [later[@"probe"][@"analysis"][@"detector"][@"requests"] isEqual:paused[@"probe"][@"analysis"][@"detector"][@"requests"]],
        "Off must preserve depth and forwarding without new inference");
    require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; }), "Resume failed");
    report[@"strength_resumed"] = wait(controller, trace, [revision](NSDictionary *s) {
        NSDictionary *detector = s[@"probe"][@"analysis"][@"detector"];
        return [detector[@"state"] isEqual:@"ready"] && [detector[@"applied_strength"] isEqual:@"gentle"] &&
            [detector[@"applied_control_revision"] unsignedLongLongValue] == revision + 2;
    }, 8);
    report[@"strength_changes"] = changes;
    report[@"strength_paused"] = paused;
    report[@"strength_stable_original"] = later;
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 6) return 2;
    signal(SIGPIPE, SIG_IGN);
    @autoreleasepool {
        HearloBridgeController *controller = [[HearloBridgeController alloc] initWithWorkerURL:[NSURL fileURLWithPath:@(argv[1])]];
        NSString *application = @(argv[2]);
        NSString *scenario = @(argv[3]);
        NSString *target = argc >= 5 ? @(argv[4]) : @"TestOutput";
        NSString *initialOutput = argc == 6 ? @(argv[5]) : @"BuiltInSpeakerDevice";
        NSString *servicePath = [[@(argv[1]).stringByDeletingLastPathComponent stringByDeletingLastPathComponent]
            stringByAppendingPathComponent:@"XPCServices/HearloDetector.xpc/Contents/MacOS/HearloDetector"];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ @autoreleasepool {
            NSMutableDictionary *report = [@{@"status":@"failed", @"scenario":scenario, @"controller_pid":@(getpid())} mutableCopy];
            NSMutableArray *trace = [NSMutableArray array];
            int result = 1;
            try {
                NSString *error = action(^(ErrorReply reply) {
                    [controller startApplication:application outputUID:initialOutput processingEnabled:NO strength:@"strong" reply:reply];
                });
                const bool launchFailure = [scenario isEqual:@"launch_failure"];
                require(launchFailure ? error != nil : error == nil, "Unexpected application/output start result");
                if (launchFailure || [scenario isEqual:@"expect_failure"]) {
                    NSDictionary *failed = wait(controller, trace, [](NSDictionary *s) {
                        return [s[@"phase"] isEqual:@"failed"] && [s[@"worker_pid"] intValue] == 0;
                    }, 6);
                    report[@"failure"] = failed;
                    require(failed[@"error"] != NSNull.null, "Keep the failure visible until explicitly stopped");
                    stop(controller);
                    NSDictionary *stopped = state(controller);
                    report[@"after_stop"] = stopped;
                    require(stopped[@"error"] == NSNull.null && ![stopped[@"processing_requested"] boolValue],
                            "Stopping an exited worker must acknowledge the error and keep processing off");
                    for (NSString *key in @[@"application", @"output_uid", @"preferred_output_uid", @"processing_strength", @"probe"])
                        require([stopped[key] isEqual:failed[key]], "Stop must preserve the previous route and diagnostic evidence");
                    stop(controller);
                    report[@"after_repeated_stop"] = state(controller);
                } else {
                    NSDictionary *initial = wait(controller, trace, [scenario](NSDictionary* s) {
                        return ([scenario isEqual:@"source_idle_start"] || [scenario isEqual:@"source_idle_stop"] ||
                                [scenario isEqual:@"switch_idle"] || [scenario isEqual:@"fallback_idle"]) ?
                            [s[@"phase"] isEqual:@"running"] && [s[@"waiting_for_source"] boolValue] : healthy(s);
                    }, 5);
                    report[@"initial"] = initial;
                    const pid_t worker = [initial[@"worker_pid"] intValue];
                    report[@"worker_pid"] = @(worker);
                    require([initial[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"disabled"] &&
                            [initial[@"probe"][@"analysis"][@"detector"][@"requests"] unsignedLongLongValue] == 0,
                            "Initial original-only mode must never start inference");
                    if ([scenario isEqual:@"source_idle_stop"]) {
                        require([initial[@"probe"][@"frames"] unsignedLongLongValue] == 0, "Stop before first callback");
                        stop(controller);
                    } else if ([scenario isEqual:@"source_idle_resume"] || [scenario isEqual:@"source_idle_start"]) {
                        auto idle = wait(controller, trace, [](NSDictionary* s) {
                            return [s[@"waiting_for_source"] boolValue] &&
                                [s[@"probe"][@"source_activity"][@"state"] isEqual:@"idle"];
                        });
                        report[@"idle"] = idle;
                        const auto frames = [idle[@"probe"][@"frames"] unsignedLongLongValue];
                        std::this_thread::sleep_for(std::chrono::milliseconds(700));
                        auto waiting = state(controller);
                        require([waiting[@"phase"] isEqual:@"running"] && waiting[@"error"] == NSNull.null &&
                            [waiting[@"worker_pid"] intValue] == worker &&
                            [waiting[@"probe"][@"frames"] unsignedLongLongValue] == frames,
                            "Known idle must outlive callback deadline without replacing the worker");
                        report[@"waiting"] = waiting;
                        report[@"resumed"] = wait(controller, trace, [worker, frames](NSDictionary* s) {
                            return healthy(s) && ![s[@"waiting_for_source"] boolValue] &&
                                [s[@"worker_pid"] intValue] == worker &&
                                [s[@"probe"][@"frames"] unsignedLongLongValue] > frames + 48000;
                        });
                    } else if ([scenario hasPrefix:@"source_idle_recovery"]) {
                        const bool stopWhileWaiting = [scenario isEqual:@"source_idle_recovery_stop"];
                        require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; }),
                                "Prepare processing before automatic idle recovery");
                        int activeWorker = worker;
                        for (int attempt = 1; attempt <= 2; ++attempt) {
                            wait(controller, trace, [activeWorker](NSDictionary* s) {
                                return [s[@"waiting_for_source"] boolValue] && [s[@"worker_pid"] intValue] == activeWorker &&
                                    [s[@"probe"][@"source_activity"][@"state"] isEqual:@"idle"];
                            });
                            auto regained = wait(controller, trace, [activeWorker](NSDictionary* s) {
                                return [s[@"phase"] isEqual:@"waiting_for_source"] && [s[@"waiting_for_source"] boolValue] &&
                                    [s[@"worker_pid"] intValue] != activeWorker && [s[@"worker_pid"] intValue] > 0;
                            });
                            require(kill(activeWorker, 0) != 0 && errno == ESRCH,
                                    "The replaced Tap worker must have exited before the new route");
                            require(regained[@"error"] == NSNull.null && [regained[@"processing_requested"] boolValue] &&
                                    [regained[@"idle_recovery_attempts"] intValue] == attempt,
                                    "Recover once per confirmed playback stop and preserve the requested mode");
                            activeWorker = [regained[@"worker_pid"] intValue];
                            std::this_thread::sleep_for(std::chrono::milliseconds(650));
                            const auto waiting = state(controller);
                            require([waiting[@"phase"] isEqual:@"waiting_for_source"] &&
                                    [waiting[@"probe"][@"event"] isEqual:@"source_observed"] &&
                                    ![waiting[@"has_audio"] boolValue] && [waiting[@"worker_pid"] intValue] == activeWorker,
                                    "Idle recovery must wait past the activation deadline without starting audio I/O");
                            if (stopWhileWaiting) {
                                stop(controller);
                                report[@"stopped"] = state(controller);
                                break;
                            }
                            report[@"resumed"] = wait(controller, trace, [activeWorker](NSDictionary *s) {
                                return healthy(s) && ![s[@"waiting_for_source"] boolValue] && [s[@"worker_pid"] intValue] == activeWorker;
                            });
                        }
                    } else if ([scenario isEqual:@"model_switch"]) {
                        require(!action(^(ErrorReply reply) { [controller setProcessingModel:@"qwen-metal" reply:reply]; }), "Qwen selection rejected");
                        auto qwen = wait(controller, trace, [](NSDictionary *s) {
                            return [s[@"probe"][@"analysis"][@"detector"][@"applied_model"] isEqual:@"qwen-metal"];
                        });
                        require(![qwen[@"processing_requested"] boolValue] && [qwen[@"worker_pid"] intValue] == worker,
                            "Selecting Qwen must preserve paused audio and worker");
                        require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; }), "Enable Qwen rejected");
                        wait(controller, trace, [](NSDictionary *s) { return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"]; });
                        require(!action(^(ErrorReply reply) { [controller setProcessingModel:@"light" reply:reply]; }), "Light selection rejected");
                        auto light = wait(controller, trace, [](NSDictionary *s) {
                            return [s[@"probe"][@"analysis"][@"detector"][@"applied_model"] isEqual:@"light"];
                        });
                        require([light[@"processing_requested"] boolValue] && [light[@"worker_pid"] intValue] == worker &&
                            [light[@"processing_model"] isEqual:@"light"], "Model switch must preserve route and enabled state");
                        report[@"qwen_paused"] = qwen; report[@"light_enabled"] = light;
                    } else if ([scenario isEqual:@"sampling"]) {
                        require(!action(^(ErrorReply reply){[controller setEffectSamplingEnabled:YES reply:reply];}),"Explicit capture start");
                        auto capturing=wait(controller,trace,[](NSDictionary* s){return [s[@"effect_sample"][@"state"] isEqual:@"capturing"];});
                        require(![capturing[@"processing_requested"] boolValue] && [capturing[@"worker_pid"] intValue]==worker,
                                "Sampling must not restart or enable processing");
                        require(action(^(ErrorReply reply){[controller setEffectSamplingEnabled:YES reply:reply];})!=nil,"Reject concurrent capture");
                        require(!action(^(ErrorReply reply){[controller markEffectSampleWithReply:reply];}),"Mark after hearing a problem");
                        auto marked=wait(controller,trace,[](NSDictionary* s){return [s[@"effect_sample"][@"state"] isEqual:@"ending"];});
                        require([marked[@"effect_sample"][@"marker_count"] intValue]==1,"Marker survives bridge state");
                        require(!action(^(ErrorReply reply){[controller setEffectSamplingEnabled:NO reply:reply];}),"Explicit capture stop");
                        wait(controller,trace,[](NSDictionary* s){return [s[@"effect_sample"][@"state"] isEqual:@"ready"];});
                        require(!action(^(ErrorReply reply){[controller setEffectSamplingEnabled:YES reply:reply];}),"A new explicit capture can start");
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        require(![state(controller)[@"effect_sample"][@"state"] isEqual:@"ready"],
                                "An old completed event must not make a newly requested capture exportable");
                        wait(controller,trace,[](NSDictionary* s){return [s[@"effect_sample"][@"state"] isEqual:@"capturing"];});
                        require(!action(^(ErrorReply reply){[controller setProcessingEnabled:NO reply:reply];}),"Keep processing off while recording");
                        // No state reads: even with processing off, the UI lease must stop recording.
                        std::this_thread::sleep_for(std::chrono::milliseconds(5600));
                        report[@"sample_after_lease_expiry"]=wait(controller,trace,[](NSDictionary* s){return [s[@"effect_sample"][@"state"] isEqual:@"ready"];});
                        require(!action(^(ErrorReply reply){[controller setEffectSamplingEnabled:YES reply:reply];}),"Restart only on explicit recording command");
                        wait(controller,trace,[](NSDictionary* s){return [s[@"effect_sample"][@"state"] isEqual:@"capturing"];});
                        [controller controllerDisconnected];
                        report[@"sample_after_disconnect"]=wait(controller,trace,[](NSDictionary* s){return [s[@"effect_sample"][@"state"] isEqual:@"ready"];});
                    } else if ([scenario isEqual:@"strength"]) {
                        strengthTrial(controller, trace, report, worker);
                    } else if ([scenario hasPrefix:@"fallback_"]) {
                        fallbackTrial(controller, trace, report, scenario, worker, target);
                    } else if ([scenario hasPrefix:@"switch_"]) {
                        switchTrial(controller, trace, report, scenario, worker, target);
                    } else if ([scenario isEqual:@"controller_lease_failure"]) {
                        require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; }), "Enable before failure failed");
                        wait(controller, trace, [](NSDictionary *s) { return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"]; });
                        require(kill(worker, SIGSTOP) == 0, "Could not suspend own worker");
                        std::this_thread::sleep_for(std::chrono::seconds(6));
                        NSDictionary *failed = state(controller);
                        report[@"route_failure"] = failed;
                        require([failed[@"phase"] isEqual:@"failed"] && [failed[@"worker_pid"] intValue] == 0, "Playback watchdog must end failed route");
                        require([failed[@"controller_timeout_count"] intValue] == 0, "Failed routing must clear its UI control lease");
                    } else if ([scenario isEqual:@"hang_worker"]) {
                        const double sent = now();
                        require(kill(worker, SIGSTOP) == 0, "Could not suspend owned worker");
                        NSDictionary *failed = wait(controller, trace, [](NSDictionary *s) {
                            return [s[@"phase"] isEqual:@"failed"] && [s[@"worker_pid"] intValue] == 0;
                        }, 2);
                        report[@"failure_observed_ms"] = @((now() - sent) * 1000);
                        report[@"failure"] = failed;
                        require([report[@"failure_observed_ms"] doubleValue] < 1000, "Native watchdog failed to reclaim a suspended worker within one second");
                        error = action(^(ErrorReply reply) {
                            [controller startApplication:application outputUID:@"BuiltInSpeakerDevice" processingEnabled:NO strength:@"strong" reply:reply];
                        });
                        require(!error, "Could not start a fresh worker after reclaiming the old one");
                        report[@"restarted"] = wait(controller, trace, healthy, 5);
                    } else {
                        error = action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; });
                        require(!error, "Could not enable experimental processing");
                        report[@"enabled"] = wait(controller, trace, [](NSDictionary *s) {
                            return [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"] &&
                                [s[@"probe"][@"playback"][@"detection"][@"accepted"] unsignedLongLongValue] > 0;
                        }, 8);
                        if ([scenario hasPrefix:@"recover_"]) recoveryTrial(controller, trace, report, scenario, servicePath, worker);
                        if ([scenario isEqual:@"controller_lease"]) {
                            for (int i = 0; i < 6; ++i) {
                                std::this_thread::sleep_for(std::chrono::seconds(1));
                                require([state(controller)[@"processing_requested"] boolValue], "Regular UI state reads must renew processing control");
                            }
                            // Observe the actual control pipe before querying state again.
                            std::this_thread::sleep_for(std::chrono::seconds(6));
                            NSString *commands = [NSString stringWithContentsOfFile:target encoding:NSUTF8StringEncoding error:nil];
                            require([commands hasSuffix:@"pause\n"], "No UI queries: timer must pause worker before the next query");
                            NSDictionary *expired = state(controller);
                            report[@"lease_expired"] = expired;
                            require(![expired[@"processing_requested"] boolValue] &&
                                    [expired[@"controller_timeout_count"] intValue] == 1 &&
                                    [expired[@"worker_pid"] intValue] == worker,
                                    "Expiry must preserve original routing and record one controller timeout");
                            const auto requests = [expired[@"probe"][@"analysis"][@"detector"][@"requests"] unsignedLongLongValue];
                            std::this_thread::sleep_for(std::chrono::seconds(6));
                            NSDictionary *original = state(controller);
                            require(![original[@"processing_requested"] boolValue] &&
                                    [original[@"probe"][@"analysis"][@"detector"][@"requests"] unsignedLongLongValue] == requests &&
                                    [original[@"controller_timeout_count"] intValue] == 1,
                                    "Original mode and late queries must neither expire again nor resume processing");
                            require([[NSString stringWithContentsOfFile:target encoding:NSUTF8StringEncoding error:nil] isEqual:commands],
                                    "Disabled control lease must not repeatedly send pause");
                            require(!action(^(ErrorReply reply) { [controller setProcessingEnabled:YES reply:reply]; }),
                                    "Explicit resume must rearm processing control");
                            report[@"lease_resumed"] = wait(controller, trace, [requests](NSDictionary *s) {
                                return [s[@"processing_requested"] boolValue] &&
                                    [s[@"probe"][@"analysis"][@"detector"][@"requests"] unsignedLongLongValue] > requests;
                            });
                        }
                        [controller controllerDisconnected];
                        NSDictionary *paused = wait(controller, trace, [](NSDictionary *s) {
                            return ![s[@"processing_requested"] boolValue] &&
                                [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"disabled"];
                        });
                        report[@"disconnected"] = paused;
                        const auto frames = [paused[@"probe"][@"frames"] unsignedLongLongValue];
                        NSDictionary *later = wait(controller, trace, [frames](NSDictionary *s) {
                            return [s[@"probe"][@"frames"] unsignedLongLongValue] >= frames + 48000;
                        });
                        require([later[@"worker_pid"] intValue] == worker &&
                            [later[@"probe"][@"analysis"][@"detector"][@"requests"] isEqual:paused[@"probe"][@"analysis"][@"detector"][@"requests"]],
                            "Controller loss must pause inference while the same worker keeps playing");
                        report[@"after_disconnect"] = later;
                    }
                    if ([state(controller)[@"worker_pid"] intValue] != 0) stop(controller);
                    report[@"terminal"] = state(controller);
                }
                report[@"status"] = @"passed";
                result = 0;
            } catch (const std::exception& error) {
                report[@"error"] = @(error.what());
                try { (void)action(^(ErrorReply reply) { [controller stopWithReply:reply]; }); } catch (...) {}
            }
            report[@"trace"] = trace;
            NSData *data = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nil];
            fwrite(data.bytes, 1, data.length, stdout); fputc('\n', stdout); fflush(stdout);
            exit(result);
        }});
        [NSRunLoop.currentRunLoop run];
    }
    return 1;
}
