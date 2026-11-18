#include "../Tools/AudioProbe/AsyncDiscovery.hpp"
#include "../Tools/AudioProbe/ProcessExclusionCache.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <poll.h>
#include <thread>

using hearlo::AsyncDiscovery;
using Clock = std::chrono::steady_clock;
static void verify(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
static void passed(const char* name) { std::printf("PASS %s\n", name); }
template<class Predicate> static void until(Predicate predicate) {
    const auto end = Clock::now() + std::chrono::seconds(3);
    while (Clock::now() < end) {
        if (predicate()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    throw std::runtime_error("Timed out waiting for owned query");
}
struct Gate {
    std::mutex mutex;
    std::condition_variable condition;
    std::atomic<bool> entered{false}, released{false}, finished{false};
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        entered.store(true);
        condition.wait(lock, [&] { return released.load(); });
    }
    void release() { std::lock_guard<std::mutex> lock(mutex); released.store(true); condition.notify_one(); }
};
template<class Value> static typename AsyncDiscovery<Value>::Result take(AsyncDiscovery<Value>& query) {
    std::optional<typename AsyncDiscovery<Value>::Result> result;
    until([&] { if (!result) result = query.take(); return result.has_value(); });
    return std::move(*result);
}
struct Child {
    NSTask* task = [NSTask new];
    NSPipe* input = [NSPipe pipe];
    NSPipe* output = [NSPipe pipe];
    explicit Child(NSString* executable) {
        task.executableURL = [NSURL fileURLWithPath:executable];
        task.arguments = @[@"--child"];
        task.standardInput = input; task.standardOutput = output;
        NSError* error = nil;
        verify([task launchAndReturnError:&error], "Owned child launch failed");
        pollfd fd{output.fileHandleForReading.fileDescriptor, POLLIN, 0};
        verify(poll(&fd, 1, 2000) > 0, "Owned child readiness failed");
        char ready = 0;
        verify(read(fd.fd, &ready, 1) == 1 && ready == 'R', "Owned child not ready");
    }
    ~Child() { if (task.running) [task terminate]; [task waitUntilExit]; }
    pid_t pid() const { return task.processIdentifier; }
    void exec() { [input.fileHandleForWriting writeData:[@"E" dataUsingEncoding:NSUTF8StringEncoding]]; }
};

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--child") {
        write(STDOUT_FILENO, "R", 1);
        char command = 0;
        if (read(STDIN_FILENO, &command, 1) == 1 && command == 'E') execl("/bin/sleep", "sleep", "10", nullptr);
        return 0;
    }
    @autoreleasepool {
        try {
            AsyncDiscovery<int> query;
            verify(query.request([] { return 7; }), "Initial query rejected");
            auto normal = take(query);
            verify(normal.generation == 1 && normal.value == 7 && !normal.error && !query.take(), "Result not delivered exactly once");
            passed("single_result_delivery");

            auto gate = std::make_shared<Gate>();
            verify(query.request([gate] { gate->wait(); gate->finished.store(true); return 9; }), "Held query rejected");
            until([&] { return gate->entered.load(); });
            for (unsigned i = 0; i < 1000; ++i) verify(!query.request([] { return 8; }), "Queued a second query");
            verify(!query.take(), "Published incomplete result");
            passed("one_in_flight_no_queue_growth");
            query.invalidate();
            for (unsigned i = 0; i < 1000; ++i) verify(!query.request([] { return 8; }), "Generation change queued work behind a held query");
            verify(!gate->released.load(), "Generation change waited for query");
            gate->release();
            until([&] { return gate->finished.load() && gate.use_count() == 1; });
            until([&] { return query.request([] { return 11; }); });
            auto current = take(query);
            verify(current.generation == 2 && current.value == 11, "Old route query published after generation change");
            passed("late_old_generation_discarded");

            AsyncDiscovery<int> replacement(true);
            auto old = std::make_shared<Gate>();
            auto second = std::make_shared<Gate>();
            verify(replacement.request([old](const std::atomic_bool& cancelled) {
                old->wait();
                old->finished.store(cancelled.load());
                return 1;
            }), "Start old membership scan");
            until([&] { return old->entered.load(); });
            replacement.invalidate();
            verify(replacement.request([second](const std::atomic_bool& cancelled) {
                second->wait();
                second->finished.store(cancelled.load());
                return 2;
            }), "Start first replacement scan");
            until([&] { return second->entered.load(); });
            replacement.invalidate();
            verify(!replacement.request([] { return 3; }), "Two blocked system calls must bound the active scans");
            old->release();
            until([&] { return replacement.request([] { return 3; }); });
            auto latest = take(replacement);
            verify(latest.generation == 3 && latest.value == 3 && old->finished, "New scan uses the first released slot");
            second->release();
            until([&] { return second->finished.load() && second.use_count() == 1; });
            verify(!replacement.take(), "A second obsolete scan cannot replace the newest result");
            passed("consecutive_membership_changes_cancel_both_obsolete_scans");

            verify(query.request([]() -> int { throw std::runtime_error("query failed"); }), "Error query rejected");
            auto failed = take(query);
            verify(!failed.value && failed.error, "Query failure hidden as empty membership");
            bool explicitError = false;
            try { std::rethrow_exception(failed.error); }
            catch (const std::runtime_error& error) { explicitError = std::string(error.what()) == "query failed"; }
            verify(explicitError, "Query error changed");
            passed("query_failure_is_explicit");

            gate = std::make_shared<Gate>();
            verify(query.request([gate] { gate->finished.store(true); return 15; }), "Ready-result query rejected");
            until([&] { return gate->finished.load() && gate.use_count() == 1; });
            query.invalidate();
            verify(!query.take(), "Already completed old result survived route change");
            passed("completed_old_generation_discarded");

            gate = std::make_shared<Gate>();
            auto owner = std::make_unique<AsyncDiscovery<int>>();
            owner->request([gate] { gate->wait(); gate->finished.store(true); return 12; });
            until([&] { return gate->entered.load(); });
            owner.reset();
            verify(!gate->released.load(), "Owner destruction waited on query");
            gate->release(); until([&] { return gate->finished.load() && gate.use_count() == 1; });
            passed("destruction_does_not_wait_or_use_destroyed_owner");

            AsyncDiscovery<int> closed;
            gate = std::make_shared<Gate>();
            closed.request([gate] { gate->wait(); gate->finished.store(true); return 13; });
            until([&] { return gate->entered.load(); });
            closed.close(); gate->release(); until([&] { return gate->finished.load() && gate.use_count() == 1; });
            verify(!closed.request([] { return 14; }) && !closed.take(), "Closed query accepted work or late result");
            passed("closed_owner_rejects_late_result_and_new_work");

            for (const bool exec : {false, true}) {
                Child child([NSURL fileURLWithPath:@(argv[0])].URLByResolvingSymlinksInPath.path);
                using Watch = hearlo::ProcessExclusionCache::Watch;
                AsyncDiscovery<std::unique_ptr<Watch>> selected;
                gate = std::make_shared<Gate>();
                const pid_t pid = child.pid();
                selected.request([gate, pid] {
                    auto watch = std::make_unique<Watch>(pid);
                    if (!watch->unchanged()) throw std::runtime_error("Cannot watch owned identity");
                    gate->wait();
                    return watch;
                });
                until([&] { return gate->entered.load(); });
                if (exec) child.exec();
                else { [child.task terminate]; [child.task waitUntilExit]; }
                gate->release();
                auto result = take(selected);
                verify(result.value && !result.error, "Guarded candidate missing");
                until([&] { return !(*result.value)->unchanged(); });
                passed(exec ? "same_pid_exec_invalidates_held_candidate" : "exit_invalidates_held_candidate");
            }
            return 0;
        } catch (const std::exception& error) { std::fprintf(stderr, "FAIL %s\n", error.what()); return 1; }
    }
}
