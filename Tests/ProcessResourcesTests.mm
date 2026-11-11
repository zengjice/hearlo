#include "../Shared/ProcessResourcesJSON.h"
#include <cstdio>
#include <atomic>
#include <stdexcept>
#include <thread>

using Sampler = hearlo::ProcessResourceSampler;
static unsigned reads;
static std::optional<Sampler::Reading> nextReading;
static std::optional<Sampler::Reading> fakeRead() { ++reads; return nextReading; }
static std::atomic<unsigned> blockedReads{0};
static std::atomic<bool> failedRead{false};
static dispatch_semaphore_t readEntered, releaseRead;
static std::optional<Sampler::Reading> blockedRead() {
    ++blockedReads;
    dispatch_semaphore_signal(readEntered);
    dispatch_semaphore_wait(releaseRead, DISPATCH_TIME_FOREVER);
    if (failedRead.load()) return std::nullopt;
    return Sampler::Reading{1000 * blockedReads.load(), 100};
}
static void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
static void passed(const char* name) { std::printf("PASS %s\n", name); }
static uint64_t cpu() {
    rusage r{}; require(getrusage(RUSAGE_SELF, &r) == 0, "getrusage failed");
    return (r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1000000ULL + r.ru_utime.tv_usec + r.ru_stime.tv_usec;
}

int main() {
    @autoreleasepool {
        try {
            const auto zero = Sampler::Clock::time_point{};
            Sampler sampler(fakeRead);
            nextReading = Sampler::Reading{1000, 100};
            auto s = sampler.snapshot(zero);
            require(s.available && s.samples == 1 && s.intervalWallUS == 0 && s.observedCPUUS == 0 && s.residentBytes == 100,
                    "First reading must not invent a CPU interval");
            passed("first_sample_has_no_cpu_interval");
            nextReading = Sampler::Reading{401000, 150};
            s = sampler.snapshot(zero + std::chrono::milliseconds(999));
            require(reads == 1 && s.ageUS == 999000 && s.residentBytes == 100, "One-second sampling bound");
            passed("sampling_rate_and_age");
            s = sampler.snapshot(zero + std::chrono::seconds(1));
            require(s.samples == 2 && s.intervalCPUUS == 400000 && s.intervalWallUS == 1000000 &&
                    s.observedCPUUS == 400000 && s.observedWallUS == 1000000 && s.sampledPeakResidentBytes == 150,
                    "CPU deltas must use whole-process time and actual elapsed time");
            passed("cpu_and_sampled_rss_accounting");
            nextReading.reset(); s = sampler.snapshot(zero + std::chrono::seconds(2));
            require(!s.available && s.errors == 1 && s.samples == 2 && s.ageUS == 1000000 && s.residentBytes == 150,
                    "Failed reads must remain visibly unavailable");
            passed("failure_is_not_zero_usage");
            nextReading = Sampler::Reading{600000, 90}; s = sampler.snapshot(zero + std::chrono::seconds(3));
            require(s.available && s.errors == 1 && s.intervalWallUS == 2000000 && s.intervalCPUUS == 199000 &&
                    s.observedCPUUS == 599000 && s.sampledPeakResidentBytes == 150 && s.residentBytes == 90,
                    "Recovery must cover elapsed failed interval and retain peak");
            passed("recovery_uses_last_valid_baseline");
            nextReading = Sampler::Reading{10, 10}; s = sampler.snapshot(zero + std::chrono::seconds(4));
            require(!s.available && s.errors == 2 && s.samples == 3, "Regressing counters must not underflow");
            passed("regressing_cpu_rejected");
            Sampler firstFailure(fakeRead); nextReading.reset(); s = firstFailure.snapshot(zero);
            require(!s.available && s.samples == 0 && s.errors == 1 && s.observedWallUS == 0, "No synthetic baseline");
            nextReading = Sampler::Reading{500, 50}; s = firstFailure.snapshot(zero + std::chrono::seconds(2));
            require(s.available && s.samples == 1 && s.observedCPUUS == 0 && s.observedWallUS == 0, "First valid baseline after failure");
            passed("initial_failure_and_first_success");

            auto data = hearlo::processResourcesJSON(s);
            auto decoded = hearlo::processResourcesFromJSON(data);
            require(decoded && decoded->available && decoded->residentBytes == s.residentBytes, "Typed JSON round trip");
            for (id invalid in @[@YES, @(-1), @(1.25), @"PRIVATE", NSNull.null]) {
                NSMutableDictionary* bad = [data mutableCopy]; bad[@"resident_bytes"] = invalid;
                require(!hearlo::processResourcesFromJSON(bad), "Malformed numeric resource field accepted");
            }
            NSMutableDictionary* bad = [data mutableCopy]; bad[@"available"] = @1;
            require(!hearlo::processResourcesFromJSON(bad), "Numeric flag accepted");
            passed("resource_json_rejects_malformed_types");
            hearlo::ProcessResourceMailbox mailbox;
            require(!mailbox.snapshot().available, "Missing remote sample is unavailable");
            mailbox.store(s); std::this_thread::sleep_for(std::chrono::milliseconds(2));
            require(mailbox.snapshot().ageUS >= 1000, "Remote sample age must advance");
            mailbox.unavailable(); require(!mailbox.snapshot().available && mailbox.snapshot().samples == 1, "Keep last sample explicitly unavailable");
            mailbox.reset(); require(mailbox.snapshot().samples == 0, "New connection clears old samples");
            passed("remote_freshness_and_reset");

            readEntered = dispatch_semaphore_create(0);
            releaseRead = dispatch_semaphore_create(0);
            hearlo::AsyncProcessResourceSampler asynchronous(blockedRead);
            require(!asynchronous.snapshot().available, "First async sample must be unavailable while pending");
            require(dispatch_semaphore_wait(readEntered, dispatch_time(DISPATCH_TIME_NOW, 1000000000)) == 0,
                    "Async reader did not start");
            const auto waitingSince = Sampler::Clock::now();
            for (unsigned i = 0; i < 20; ++i) {
                require(!asynchronous.snapshot().available, "Pending reader invented usage");
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
            require(blockedReads.load() == 1 && Sampler::Clock::now() - waitingSince < std::chrono::seconds(1),
                    "Blocked diagnostics stalled callers or queued additional reads");
            dispatch_semaphore_signal(releaseRead);
            auto awaitSamples = [&](uint64_t samples, uint64_t errors) {
                const auto deadline = Sampler::Clock::now() + std::chrono::seconds(1);
                hearlo::ProcessResourceSnapshot value;
                do {
                    value = asynchronous.snapshot();
                    if (value.samples == samples && value.errors == errors) return value;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                } while (Sampler::Clock::now() < deadline);
                throw std::runtime_error("Async result did not arrive");
            };
            auto asyncValue = awaitSamples(1, 0);
            require(asyncValue.available && asyncValue.ageUS >= 600000,
                    "Async age must include the slow system query");
            passed("blocked_reader_isolated_and_sample_age_preserved");
            for (unsigned i = 0; i < 100; ++i) (void)asynchronous.snapshot();
            require(blockedReads.load() == 1, "Completed read ignored one-second rate limit");
            std::this_thread::sleep_for(std::chrono::milliseconds(1010));
            failedRead.store(true);
            auto cached = asynchronous.snapshot();
            require(cached.samples == 1 && cached.ageUS >= asyncValue.ageUS + 1000000,
                    "Cached sample must age during refresh");
            require(dispatch_semaphore_wait(readEntered, dispatch_time(DISPATCH_TIME_NOW, 1000000000)) == 0,
                    "Async refresh did not start");
            dispatch_semaphore_signal(releaseRead);
            asyncValue = awaitSamples(1, 1);
            require(!asyncValue.available && asyncValue.residentBytes == 100,
                    "Failed refresh must preserve counters and report unavailable");
            passed("async_rate_limit_and_failed_refresh");
            failedRead.store(false);
            std::this_thread::sleep_for(std::chrono::milliseconds(1010));
            (void)asynchronous.snapshot();
            require(dispatch_semaphore_wait(readEntered, dispatch_time(DISPATCH_TIME_NOW, 1000000000)) == 0,
                    "Failed reader prevented later refresh");
            dispatch_semaphore_signal(releaseRead);
            asyncValue = awaitSamples(2, 1);
            require(asyncValue.available && asyncValue.intervalCPUUS == 2000 && asyncValue.intervalWallUS >= 2000000,
                    "Async recovery lost the last valid baseline");
            passed("async_recovery_after_failed_refresh");
            {
                hearlo::AsyncProcessResourceSampler temporary(blockedRead);
                (void)temporary.snapshot();
                require(dispatch_semaphore_wait(readEntered, dispatch_time(DISPATCH_TIME_NOW, 1000000000)) == 0,
                        "Temporary reader did not start");
            }
            dispatch_semaphore_signal(releaseRead);
            passed("sampler_destruction_does_not_wait_for_system_query");

            const auto before = cpu(); const auto actual = Sampler::readSelf(); const auto after = cpu();
            require(actual && actual->cpuUS >= before && actual->cpuUS <= after && actual->residentBytes > 0,
                    "Real whole-process CPU must agree with independent getrusage bounds");
            passed("real_cpu_and_rss_reading");
            Sampler real; auto initial = real.snapshot();
            const auto until = Sampler::Clock::now() + std::chrono::milliseconds(50);
            volatile uint64_t work = 0;
            while (Sampler::Clock::now() < until) work = work + 1;
            std::this_thread::sleep_for(std::chrono::milliseconds(1010));
            auto final = real.snapshot();
            require(initial.available && final.available && final.samples == 2 && final.intervalCPUUS > 0 &&
                    final.intervalWallUS >= 1000000 && final.observedCPUUS == final.intervalCPUUS,
                    "Real load must produce a valid observed CPU interval");
            (void)work; passed("real_load_interval");

            const auto readStart = cpu();
            for (unsigned i = 0; i < 1000; ++i) require(Sampler::readSelf().has_value(), "Cost read failed");
            const auto readCPU = cpu() - readStart;
            (void)hearlo::processResourcesJSON();
            const auto jsonStart = cpu();
            for (unsigned i = 0; i < 1000; ++i) { @autoreleasepool { (void)hearlo::processResourcesJSON(); } }
            const auto jsonCPU = cpu() - jsonStart;
            require(readCPU < 1000000 && jsonCPU < 100000, "Resource diagnostics exceed fixed CPU cost gates");
            std::printf("COST read_mean_cpu_us=%.3f cached_json_mean_cpu_us=%.3f\n", readCPU / 1000.0, jsonCPU / 1000.0);
            passed("bounded_sampling_cpu_cost");
            return 0;
        } catch (const std::exception& error) { std::fprintf(stderr, "FAIL %s\n", error.what()); return 1; }
    }
}
