#import "BridgeController.h"
#include <chrono>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace {
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void require(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
NSDictionary *state(HearloBridgeController *controller) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSData *data = nil;
    [controller readStateWithReply:^(NSData *value) { data = value; dispatch_semaphore_signal(done); }];
    require(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 1000000000)) == 0, "State reply timed out");
    return [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
}
void emit(NSDictionary *value) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingSortedKeys error:nil];
    fwrite(data.bytes, 1, data.length, stdout); fputc('\n', stdout); fflush(stdout);
}
void stop(HearloBridgeController *controller) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSString *error = nil;
    [controller stopWithReply:^(NSString *value) { error = value; dispatch_semaphore_signal(done); }];
    require(dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 2000000000)) == 0 && !error, "Stop failed");
}
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    signal(SIGPIPE, SIG_IGN);
    @autoreleasepool {
        NSURL *file = [NSURL fileURLWithPath:@(argv[2])];
        NSURL *lock = [file.URLByDeletingLastPathComponent URLByAppendingPathComponent:@"route.lock"];
        HearloBridgeController *controller = [[HearloBridgeController alloc] initWithWorkerURL:[NSURL fileURLWithPath:@(argv[1])]
            routeLockURL:lock];
        NSData *data = [NSData dataWithContentsOfURL:file];
        NSString *mode = @(argv[3]);
        const double started = now();
        [controller restoreRouteData:data];
        // Startup restoration must be idempotent.
        [controller restoreRouteData:data];
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ @autoreleasepool {
            NSMutableArray *trace = [NSMutableArray array];
            NSMutableDictionary *report = [@{@"event":@"result", @"status":@"failed", @"controller_pid":@(getpid())} mutableCopy];
            try {
                if ([mode isEqual:@"cancel"]) stop(controller);
                NSDictionary *current = nil;
                const auto deadline = now() + 6;
                while (now() < deadline) {
                    current = state(controller);
                    [trace addObject:@{@"seconds":@(now() - started), @"state":current}];
                    if ([mode isEqual:@"idle"] || [mode isEqual:@"cancel"]) {
                        require([current[@"worker_pid"] intValue] == 0, "Stopped settings or cancelled restoration opened audio");
                        if (now() - started > 2.4) break;
                    } else if ([mode isEqual:@"failure"]) {
                        if ([current[@"phase"] isEqual:@"failed"] && [current[@"worker_pid"] intValue] == 0) break;
                    } else if ([current[@"phase"] isEqual:@"running"] && [current[@"probe"][@"frames"] unsignedLongLongValue] > 48000) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(25));
                }
                require(now() < deadline, "Restoration state deadline expired");
                report[@"ready"] = current;
                report[@"ready_observed_ms"] = @((now() - started) * 1000);
                if ([mode isEqual:@"serve"] || [mode isEqual:@"restore"]) {
                    require(![current[@"processing_requested"] boolValue] &&
                        [current[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"disabled"] &&
                        [current[@"probe"][@"analysis"][@"detector"][@"requests"] intValue] == 0,
                        "Restoration must use original-only playback");
                    if ([mode isEqual:@"serve"]) {
                        emit(@{@"event":@"ready", @"state":current, @"controller_pid":@(getpid())});
                        std::string command;
                        std::getline(std::cin, command);
                        require(command == "stop", "Expected stop command");
                    }
                    stop(controller);
                }
                report[@"terminal"] = state(controller);
                report[@"status"] = @"passed";
            } catch (const std::exception& error) {
                report[@"error"] = @(error.what());
                try { stop(controller); } catch (...) {}
            }
            report[@"trace"] = trace;
            emit(report);
            exit([report[@"status"] isEqual:@"passed"] ? 0 : 1);
        }});
        [NSRunLoop.currentRunLoop run];
    }
}
