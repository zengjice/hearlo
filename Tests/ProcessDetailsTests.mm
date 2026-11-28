#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#import <Security/Security.h>
#include <atomic>
#include <stdexcept>
#include <sys/event.h>
#include <thread>
#include <time.h>

static constexpr AudioObjectID fakeObject = 0x7fff0011;
static pid_t fakePID = 0;
static AudioObjectPropertySelector failingProperty = 0;
static OSStatus failingStatus = noErr;
static unsigned reads = 0;
static UInt32 fakePlaying = 1;
static NSURL* matchingExecutable;
static std::atomic_bool* cancelOnRead;
static unsigned cancelAfterRead;
static uint64_t simulatedSleepNs;
static bool slowStandby;
static unsigned standbyScans;

static uint64_t testClock(clockid_t clock) {
    return clock_gettime_nsec_np(clock) + (clock == CLOCK_MONOTONIC_RAW ? simulatedSleepNs : 0);
}

static int testKqueue() { return matchingExecutable && !slowStandby ? -1 : kqueue(); }
static OSStatus testGuest(SecCodeRef host, CFDictionaryRef attributes, SecCSFlags flags, SecCodeRef* guest) {
    if (!matchingExecutable) return SecCodeCopyGuestWithAttributes(host, attributes, flags, guest);
    *guest = static_cast<SecCodeRef>(const_cast<void*>(CFRetain(CFSTR("fixture"))));
    return errSecSuccess;
}
static OSStatus testCodePath(SecStaticCodeRef code, SecCSFlags flags, CFURLRef* path) {
    if (!matchingExecutable) return SecCodeCopyPath(code, flags, path);
    *path = static_cast<CFURLRef>(CFBridgingRetain(matchingExecutable));
    return errSecSuccess;
}
static OSStatus testPropertySize(AudioObjectID object, const AudioObjectPropertyAddress* address, UInt32 qualifierSize,
                                 const void* qualifier, UInt32* size) {
    if (matchingExecutable && object == kAudioObjectSystemObject && address->mSelector == kAudioHardwarePropertyProcessObjectList) {
        *size = sizeof(AudioObjectID);
        return noErr;
    }
    return AudioObjectGetPropertyDataSize(object, address, qualifierSize, qualifier, size);
}

static OSStatus testProperty(AudioObjectID object, const AudioObjectPropertyAddress* address, UInt32 qualifierSize,
                             const void* qualifier, UInt32* size, void* value) {
    if (matchingExecutable && object == kAudioObjectSystemObject && address->mSelector == kAudioHardwarePropertyProcessObjectList) {
        if (slowStandby && standbyScans++ == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        *static_cast<AudioObjectID*>(value) = fakeObject;
        return noErr;
    }
    if (slowStandby && object == kAudioObjectSystemObject && address->mSelector == kAudioHardwarePropertyTranslatePIDToProcessObject) {
        *static_cast<AudioObjectID*>(value) = fakeObject;
        return noErr;
    }
    if (object != fakeObject)
        return AudioObjectGetPropertyData(object, address, qualifierSize, qualifier, size, value);
    ++reads;
    if (cancelOnRead && reads == cancelAfterRead) cancelOnRead->store(true);
    if (address->mSelector == failingProperty) return failingStatus;
    switch (address->mSelector) {
        case kAudioProcessPropertyPID: *static_cast<pid_t*>(value) = fakePID; return noErr;
        case kAudioProcessPropertyIsRunningOutput: *static_cast<UInt32*>(value) = fakePlaying; return noErr;
        case kAudioProcessPropertyBundleID:
            *static_cast<CFStringRef*>(value) = static_cast<CFStringRef>(CFRetain(CFSTR("com.gravtice.hearlo.metadata.test")));
            return noErr;
        default: throw std::runtime_error("Unexpected metadata property");
    }
}
#define AudioObjectGetPropertyData testProperty
#define AudioObjectGetPropertyDataSize testPropertySize
#define SecCodeCopyGuestWithAttributes testGuest
#define SecCodeCopyPath testCodePath
#define kqueue testKqueue
#define clock_gettime_nsec_np testClock
#define main audioProbeMainForDetailsTests
#include "../Tools/AudioProbe/main.mm"
#undef main
#undef AudioObjectGetPropertyData
#undef AudioObjectGetPropertyDataSize
#undef SecCodeCopyGuestWithAttributes
#undef SecCodeCopyPath
#undef kqueue
#undef clock_gettime_nsec_np
#include "../Bridge/PlaybackWatchdog.hpp"

static void require(bool condition, const char* reason) { if (!condition) throw std::runtime_error(reason); }
static void passed(const char* name) { std::printf("PASS %s\n", name); }

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        try {
            if (argc == 3 && std::string_view(argv[1]) == "--standby-fixture") {
                std::signal(SIGTERM, handleSignal);
                NSBundle* app = appForPath(@(argv[2]));
                fakePID = getppid();
                matchingExecutable = app.executableURL;
                slowStandby = true;
                hearlo::ProcessExitWatch owner(fakePID);
                hearlo::ControlHeartbeat heartbeat;
                hearlo::ProcessingControlInput input(STDIN_FILENO, &heartbeat);
                hearlo::ProcessingControl control;
                AppDiscovery discovery;
                const bool ready = waitForSelectedPlayback(app, SourceClock::now() + std::chrono::seconds(5),
                                                          owner, heartbeat, input, control, discovery);
                emit(@{@"event":ready ? @"fixture_ready" : @"fixture_stopped", @"processing_enabled":@(control.enabled(control.value()))});
                return 0;
            }
            fakePID = getpid();
            NSString* path = [NSURL fileURLWithPath:@(argv[0])].URLByResolvingSymlinksInPath.path;
            hearlo::ProcessExclusionCache cache;
            cache.beginPoll("outside-selected-scope", {fakeObject});
            cache.remember(fakeObject, fakePID, path.fileSystemRepresentation, cache.watch(fakePID), [] { return true; });
            require(cache.size() == 1, "Prepare real process exclusion");
            require(!processDetails(fakeObject, &cache) && reads == 1, "Excluded metadata must read PID only");
            passed("stable_cached_exclusion");

            failingProperty = kAudioProcessPropertyBundleID;
            failingStatus = kAudioHardwareUnspecifiedError;
            reads = 0;
            require(!processDetails(fakeObject, &cache) && reads == 1, "Do not query irrelevant outside properties");
            passed("cached_irrelevant_metadata_error");

            failingProperty = 0;
            ++fakePID;
            reads = 0;
            NSDictionary* changed = processDetails(fakeObject, &cache);
            require(changed && reads == 3 && cache.size() == 0 && [changed[@"pid"] intValue] == fakePID,
                    "PID change must invalidate exclusion and read all metadata");
            passed("pid_change_invalidates");

            reads = 0;
            NSDictionary* expected = @{@"id":@(fakeObject), @"pid":@(fakePID), @"playing":@YES,
                                       @"bundle_id":@"com.gravtice.hearlo.metadata.test"};
            require([processDetails(fakeObject) isEqualToDictionary:expected] && reads == 3, "Keep complete unfiltered metadata");
            passed("unfiltered_metadata");

            std::atomic_bool cancelled{false};
            for (const auto cut : {0u, 1u, 2u}) {
                reads = 0;
                cancelled.store(cut == 0);
                cancelOnRead = &cancelled;
                cancelAfterRead = cut;
                NSDictionary* result = processDetails(fakeObject, nullptr, &cancelled);
                cancelOnRead = nullptr;
                require(!result && reads == cut, "A cancelled metadata scan cannot start the next property read");
            }
            reads = 0;
            cancelled.store(false);
            cancelOnRead = &cancelled;
            cancelAfterRead = 1;
            const auto cutRecheck = selectedOutputActivity(@{@(fakeObject):@(fakePID)}, &cancelled);
            cancelOnRead = nullptr;
            require(!cutRecheck.activity && reads == 1, "A cancelled selected-output check cannot read playback state");
            passed("cancelled_scan_stops_before_next_coreaudio_property");

            failingProperty = kAudioProcessPropertyPID;
            failingStatus = kAudioHardwareBadObjectError;
            reads = 0;
            require(!processDetails(fakeObject, &cache) && reads == 1, "Missing PID must skip");
            passed("missing_pid");

            failingProperty = kAudioProcessPropertyIsRunningOutput;
            reads = 0;
            require(!processDetails(fakeObject, &cache) && reads == 2, "Missing output object must skip");
            passed("missing_output_object");

            failingProperty = kAudioProcessPropertyBundleID;
            failingStatus = kAudioHardwareUnspecifiedError;
            bool failed = false;
            try { (void)processDetails(fakeObject, &cache); } catch (const std::runtime_error&) { failed = true; }
            require(failed, "Preserve relevant metadata failures");
            passed("uncached_error_preserved");
            NSURL* fixture = [NSURL fileURLWithPath:[NSTemporaryDirectory()
                stringByAppendingPathComponent:[NSUUID.UUID.UUIDString stringByAppendingPathExtension:@"app"]]];
            NSURL* executable = [fixture URLByAppendingPathComponent:@"Contents/MacOS/fixture"];
            auto manager = NSFileManager.defaultManager;
            require([manager createDirectoryAtURL:executable.URLByDeletingLastPathComponent
                withIntermediateDirectories:YES attributes:nil error:nil], "Create selected app fixture");
            @try {
                require([manager createFileAtPath:executable.path contents:NSData.data attributes:nil], "Create mock guest path");
                require([@{@"CFBundleIdentifier":@"com.gravtice.hearlo.metadata.test",
                           @"CFBundleExecutable":@"fixture", @"CFBundlePackageType":@"APPL"}
                         writeToURL:[fixture URLByAppendingPathComponent:@"Contents/Info.plist"] error:nil],
                        "Write selected app fixture metadata");
                NSBundle* app = [NSBundle bundleWithURL:fixture.URLByResolvingSymlinksInPath];
                require(app.bundleIdentifier.length > 0, "Read selected app bundle");
                matchingExecutable = executable;
                failingProperty = 0;
                AppProcessSelection selection;
                NSDictionary* unresolved = appProcesses(app, true, nullptr, &selection);
                require(selection.empty() && [unresolved[@"unresolved_pids"] isEqual:@[@(fakePID)]] &&
                    [appSourceActivity(unresolved)[@"state"] isEqual:@"unknown"],
                    "A matching playing process with an unavailable lifetime watch cannot certify idle");
                passed("failed_matching_pid_revalidation_is_unknown");

                fakePlaying = 0;
                NSDictionary* stopped = appProcesses(app, true, nullptr, &selection);
                const auto observedAt = hearlo::continuousMicroseconds();
                const AppSourceObservation idleAfterMeeting{appSourceActivity(stopped), observedAt};
                require(selection.empty() && [stopped[@"unresolved_pids"] isEqual:@[@(fakePID)]] &&
                    idleAfterMeeting.idle(observedAt),
                    "A stopped output must not keep the route in unknown while waiting to revalidate membership");
                SourceProgress stopProgress;
                require(stopProgress.shouldReport(idleAfterMeeting, observedAt, false), "Publish stopped playback promptly");
                hearlo::PlaybackWatchdog stopWatchdog(0);
                stopWatchdog.observe({hearlo::WorkerEventKind::started}, 0);
                stopWatchdog.observe({hearlo::WorkerEventKind::progress, 1, 4800}, .05);
                stopWatchdog.observe({hearlo::WorkerEventKind::progress, 1, 4800, 0, false, false,
                                      idleAfterMeeting.idle(observedAt)}, .45);
                require(!stopWatchdog.expired(.56), "Stopped output keeps the confirmed route connected");
                require(stopWatchdog.expired(.96), "The worker still needs fresh reports while waiting");
                passed("unverified_stopped_output_keeps_the_route_waiting");
            } @finally {
                matchingExecutable = nil;
                fakePlaying = 1;
                [manager removeItemAtURL:fixture error:nil];
            }
            NSDictionary* idle = appSourceActivity(@{@"processes":@[@{@"playing":@NO}], @"unresolved_pids":@[]});
            require([idle[@"state"] isEqual:@"idle"], "An existing app may stop output without exiting");
            require([appSourceActivity(@{@"processes":@[], @"unresolved_pids":@[]})[@"state"] isEqual:@"idle"],
                    "No matching audio process is idle after complete discovery");
            require([appSourceActivity(@{@"processes":@[], @"unresolved_pids":@[@1]})[@"state"] isEqual:@"unknown"],
                    "Incomplete discovery must not certify inactivity");
            require([appSourceActivity(@{@"processes":@[@{@"playing":@NO},@{@"playing":@YES}], @"unresolved_pids":@[]})[@"state"] isEqual:@"playing"],
                    "Any playing child keeps callback supervision active");
            const auto nowUs = hearlo::continuousMicroseconds();
            const auto beforeSlowQuery = nowUs - 1000000;
            require([sourceActivity(idle, beforeSlowQuery)[@"observed_at_continuous_us"] unsignedLongLongValue] ==
                    beforeSlowQuery && !AppSourceObservation{idle, beforeSlowQuery}.idle(nowUs),
                    "The worker sends query start time and counts query latency toward freshness");
            require([sourceActivity(nil, beforeSlowQuery)[@"state"] isEqual:@"unknown"], "Invalidation clears old idle evidence");
            passed("source_activity_and_freshness");
            const AppSourceObservation beforeSleep{idle, hearlo::continuousMicroseconds()};
            require(beforeSleep.idle(hearlo::continuousMicroseconds()), "Idle starts fresh");
            simulatedSleepNs = 3600ULL * 1000000000ULL;
            const auto afterWake = hearlo::continuousMicroseconds();
            simulatedSleepNs = 0;
            require(!beforeSleep.idle(afterWake) && afterWake - beforeSleep.observedAtUs >= 3600000000ULL,
                    "The probe clock ages its observations during sleep");
            passed("sleep_expires_worker_idle_observation");
            using namespace std::chrono_literals;
            const auto start = SourceClock::now();
            constexpr uint64_t startUs = 1000000;
            AppSourcePoll poll(start);
            require(!poll.recheckDue(start, 4800, false), "Advancing frames avoid the extra activity check");
            require(!poll.recheckDue(start + 90ms, 4800, false), "Wait for a callback gap");
            require(poll.recheckDue(start + 150ms, 4800, false), "Recheck inside the callback budget");

            AppDiscovery discovery;
            auto scanGate = dispatch_semaphore_create(0);
            require(discovery.membership.request([scanGate] {
                dispatch_semaphore_wait(scanGate, DISPATCH_TIME_FOREVER);
                return AppProcessDiscovery{};
            }), "Start a blocked full scan");
            NSDictionary* bindings = @{@(fakeObject):@(fakePID)};
            fakePlaying = 0;
            std::optional<hearlo::AsyncDiscovery<AppSourceObservation>::Result> checked;
            @try {
                require(discovery.output.request([bindings] { return selectedOutputActivity(bindings); }),
                        "Selected output check must start while full scan is pending");
                const auto deadline = SourceClock::now() + 2s;
                while (!(checked = discovery.output.take()) && SourceClock::now() < deadline)
                    std::this_thread::sleep_for(1ms);
                require(checked && checked->value && !discovery.membership.take(),
                        "Selected output must be verified independently of the blocked full scan");
            } @finally { dispatch_semaphore_signal(scanGate); }

            // Even with 260 ms for each read and 50 ms to collect the recheck,
            // the targeted result is ready at 460 ms. The serial path is late.
            auto source = *checked->value;
            source.observedAtUs = startUs + 150000;
            source.update({@{@"state":@"playing"}, startUs});
            require(source.idle(startUs + 460000), "A scan launched before the recheck must not restore playing");
            hearlo::PlaybackWatchdog watchdog(0.0);
            watchdog.observe({hearlo::WorkerEventKind::started}, 0.0);
            watchdog.observe({hearlo::WorkerEventKind::progress, 1, 4800}, 0.0);
            SourceProgress progress;
            require(progress.shouldReport(source, startUs + 460000, false), "Publish fresh idle immediately");
            watchdog.observe({hearlo::WorkerEventKind::progress, 1, 4800, 0, false, false, true}, 0.46);
            require(!watchdog.expired(0.51) && watchdog.expired(0.97), "Idle renews the deadline once");
            require(!poll.recheckDue(start + 460ms, 4800, true), "Avoid rechecking established idle");
            passed("independent_slow_output_recheck_meets_watchdog_deadline");

            source.observedAtUs = startUs + 650000;
            require(!progress.shouldReport(source, startUs + 660000, false), "Stable idle respects a one second interval");
            require(progress.shouldReport(source, startUs + 1460000, true), "Still report on the configured interval");
            source.observedAtUs = startUs + 1470000;
            require(!progress.shouldReport(source, startUs + 1730000, false), "Refreshing expired idle does not force another report");
            SourceProgress firstIdle;
            require(firstIdle.shouldReport(source, startUs + 1900000, true) &&
                    firstIdle.shouldReport({idle, startUs + 1900000}, startUs + 1950000, false),
                    "A stale sample must not suppress the first verified idle report");
            require(!selectedOutputActivity(@{@(fakeObject):@(fakePID + 1)}).activity,
                    "A changed PID cannot certify idle on a reused object");
            passed("idle_reporting_cadence_and_binding");

            source = {}; // Core Audio membership invalidation just before SIGTERM.
            require(!source.idle(startUs + 1800000) && validateCallbackStream(0, 0, true, progress.confirmedIdle),
                    "Manual stop uses established idle even during membership recheck");
            for (const auto stop : {false, true}) {
                bool rejected = false;
                try { validateCallbackStream(0, 0, stop, !stop); }
                catch (const std::runtime_error&) { rejected = true; }
                require(rejected, "A finite probe or unconfirmed route still requires callbacks");
            }
            bool layoutRejected = false;
            try { validateCallbackStream(0, 1, true, true); } catch (const std::runtime_error&) { layoutRejected = true; }
            require(layoutRejected, "Clean idle stop does not clear format errors");
            passed("native_validation_idle_stop_after_invalidation");

            AppDiscovery membershipChange;
            auto previousCache = membershipChange.exclusions;
            auto releaseOld = dispatch_semaphore_create(0);
            auto oldEntered = dispatch_semaphore_create(0);
            require(membershipChange.membership.request([releaseOld, oldEntered, previousCache] {
                dispatch_semaphore_signal(oldEntered);
                dispatch_semaphore_wait(releaseOld, DISPATCH_TIME_FOREVER);
                AppProcessDiscovery result;
                result.complete = previousCache->size() == 0;
                result.source = {@{@"state":@"playing"}, startUs};
                return result;
            }), "Start the old membership scan");
            @try {
                require(dispatch_semaphore_wait(oldEntered, dispatch_time(DISPATCH_TIME_NOW, 2000000000)) == 0,
                        "Hold an in-flight scan before invalidation");
                membershipChange.invalidate();
                require(previousCache != membershipChange.exclusions, "A replacement scan must own a separate cache");
                // The process exits at the first 50 ms control tick. A fresh 260 ms scan
                // can be collected at 350 ms while the superseded request is still held.
                require(membershipChange.membership.request([idle] {
                    AppProcessDiscovery result;
                    result.source = {idle, startUs + 50000};
                    result.complete = true;
                    return result;
                }), "Membership change must start a new scan before the obsolete scan completes");
                require(!membershipChange.membership.request([] { return AppProcessDiscovery{}; }),
                        "A generation admits only one request");
                std::optional<hearlo::AsyncDiscovery<AppProcessDiscovery>::Result> replacement;
                const auto deadline = SourceClock::now() + 2s;
                while (!(replacement = membershipChange.membership.take()) && SourceClock::now() < deadline)
                    std::this_thread::sleep_for(1ms);
                require(replacement && replacement->value && replacement->value->source.idle(startUs + 350000),
                        "New membership evidence must reach the next control tick");
                hearlo::PlaybackWatchdog exitWatchdog(0);
                exitWatchdog.observe({hearlo::WorkerEventKind::started}, 0);
                exitWatchdog.observe({hearlo::WorkerEventKind::progress, 1, 4800}, 0);
                exitWatchdog.observe({hearlo::WorkerEventKind::progress, 1, 4800, 0, false, false, true}, .35);
                require(!exitWatchdog.expired(.5) && exitWatchdog.expired(.86),
                        "Process exit evidence must arrive within the unchanged deadline");
            } @finally { dispatch_semaphore_signal(releaseOld); }
            const auto retired = SourceClock::now() + 2s;
            while (previousCache.use_count() != 1 && SourceClock::now() < retired)
                std::this_thread::sleep_for(1ms);
            require(previousCache.use_count() == 1 && !membershipChange.membership.take(),
                    "Late completion from before the process exit is discarded");
            passed("membership_change_supersedes_slow_scan_before_watchdog_deadline");
            return 0;
        } catch (const std::exception& error) { std::fprintf(stderr, "FAIL %s\n", error.what()); return 1; }
    }
}
