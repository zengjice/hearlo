#include "PlaybackWatchdog.hpp"
#include <cstdlib>
#include <iostream>

namespace {
using hearlo::PlaybackWatchdog;
using hearlo::WorkerEvent;
using hearlo::WorkerEventKind;
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
template <typename F> void rejects(F action, const char* message) {
    bool failed = false;
    try { action(); } catch (const std::runtime_error&) { failed = true; }
    require(failed, message);
}
PlaybackWatchdog running() {
    PlaybackWatchdog watch(0, 1);
    watch.observe({WorkerEventKind::prepared}, .1);
    watch.observe({WorkerEventKind::started}, .2);
    watch.observe({WorkerEventKind::progress, 1, 512}, .3);
    return watch;
}
}

int main() {
    PlaybackWatchdog startup(0);
    require(!startup.expired(4.99) && startup.expired(5), "Startup has a finite five-second deadline");
    auto watch = running();
    require(watch.progressed() && watch.frames() == 512, "Callbacks establish actual playback progress");
    for (auto kind : {WorkerEventKind::started, WorkerEventKind::membership, WorkerEventKind::processing,
                      WorkerEventKind::controlStage})
        watch.observe({kind}, .7);
    watch.observe({WorkerEventKind::progress, 1, 512}, .79);
    require(watch.expired(.8), "Duplicate callbacks and control chatter cannot renew playback");
    rejects([&] { watch.observe({WorkerEventKind::progress, 1, 1024}, .81); }, "Late progress cannot revive an expired worker");
    watch = running();
    watch.observe({WorkerEventKind::progress, 1, 1024}, .7);
    require(!watch.expired(1.19) && watch.expired(1.2), "Only advancing frames extend the deadline");
    rejects([&] { watch.observe({WorkerEventKind::progress, 1, 512}, .8); }, "Backwards callback time is rejected");
    rejects([&] { watch.observe({WorkerEventKind::processing, 2}, .8); }, "Stale control epochs are rejected");
    rejects([&] { watch.observe({WorkerEventKind::controlStage, 2}, .8); }, "Stale stage epochs are rejected");
    startup.observe({WorkerEventKind::controlStage}, 4.9);
    require(startup.expired(5), "Initial discovery is valid but cannot extend startup");
    PlaybackWatchdog activating(0);
    activating.observe({WorkerEventKind::prepared}, .1);
    activating.observe({WorkerEventKind::controlStage}, .59);
    require(activating.expired(.6), "Stage notifications cannot extend activation");
    PlaybackWatchdog pending(0, 2, true);
    WorkerEvent observation{WorkerEventKind::sourceObserved};
    observation.sourceIdle = true;
    for (double tick : {.1, .6, 1.1, 1.6, 2.1}) pending.observe(observation, tick);
    require(pending.waitingForSource() && !pending.expired(3.09) && pending.expired(3.11),
        "Recovery can wait while fresh idle observations arrive");
    observation.sourceIdle = false;
    for (double tick : {2.6, 3.1, 3.6, 4.1}) pending.observe(observation, tick);
    require(pending.waitingForSource() && !pending.expired(5.09) && pending.expired(5.11),
        "Standby liveness is independent of stalled source discovery");
    rejects([&] { pending.observe({WorkerEventKind::prepared}, 4.7); }, "Recovery cannot activate while waiting");
    observation.sourcePlaying = true;
    pending.observe(observation, 4.8);
    require(!pending.waitingForSource() && !pending.expired(5.11), "Verified playback begins ordinary route preparation");
    pending.observe({WorkerEventKind::prepared}, 5.2);
    require(!pending.expired(5.69) && pending.expired(5.71), "Playback resuming does not relax the activation deadline");
    rejects([&] { startup.observe(observation, 4.95); }, "Ordinary startup cannot be kept alive by source observations");
    watch = running();
    watch.observe({WorkerEventKind::finished}, .4);
    rejects([&] { watch.observe({WorkerEventKind::membership}, .41); }, "Membership cannot change a finished route");
    rejects([&] { watch.observe({WorkerEventKind::controlStage}, .41); }, "Stages cannot change a finished route");
    watch.observe({WorkerEventKind::rebuilt, 2, 0, 1, false, true}, .45);
    watch.observe({WorkerEventKind::prepared, 2}, .6);
    watch.observe({WorkerEventKind::started, 2}, .7);
    require(watch.expired(.8), "Rebuild startup inherits the last real callback deadline");
    watch = running();
    watch.observe({WorkerEventKind::finished}, .4);
    rejects([&] { watch.observe({WorkerEventKind::rebuilt, 2, 0, 1, false, false}, .45); }, "Old route must be released before rebuilding");
    watch.observe({WorkerEventKind::rebuilt, 2, 0, 1, false, true}, .45);
    watch.observe({WorkerEventKind::started, 2}, .5);
    watch.observe({WorkerEventKind::progress, 2, 512}, .55);
    watch.observe({WorkerEventKind::finished, 2}, .6);
    rejects([&] { watch.observe({WorkerEventKind::rebuilt, 3, 0, 2, false, true}, .65); }, "Rebuild count remains bounded");
    watch = running();
    WorkerEvent idle{WorkerEventKind::progress, 1, 512};
    idle.sourceIdle = true;
    for (int step = 1; step <= 20; ++step) watch.observe(idle, .3 + step * .1);
    require(!watch.expired(2.79) && watch.expired(2.81), "Verified idle stays alive only with fresh worker reports");
    watch.observe({WorkerEventKind::progress, 1, 1024}, 2.6);
    require(watch.frames() == 1024 && !watch.expired(3.09), "Playback resumes on the same route after idle");
    watch.observe({WorkerEventKind::progress, 1, 1024}, 2.9);
    require(watch.expired(3.1), "Playing without new callbacks is still a failure after idle");
    watch = running();
    idle.layoutError = true;
    rejects([&] { watch.observe(idle, .4); }, "Idle cannot mask a callback layout fault");
    watch = running();
    idle.layoutError = false; idle.epoch = 2;
    rejects([&] { watch.observe(idle, .4); }, "Idle cannot cross route epochs");
    WorkerEvent backlogged{WorkerEventKind::progress, 1, 512};
    backlogged.membershipBacklogged = true;
    watch = running();
    for (double tick : {.40, .50, .60, .70, .80, .90}) watch.observe(backlogged, tick);
    require(!watch.expired(.91) && watch.expired(1.001), "Live membership rechecks can defer only to the original deadline plus 200 ms");
    idle.epoch = 1;
    watch.observe(idle, .91);
    require(!watch.expired(1.40), "Verified idle after a blocked scan keeps the existing route");
    watch = running();
    for (double tick : {.40, .50, .60, .70, .80}) watch.observe(backlogged, tick);
    watch.observe({WorkerEventKind::progress, 1, 512}, .81);
    require(watch.expired(.81), "Completing a scan without idle ends the deferral");
    watch = running();
    watch.observe(backlogged, .70);
    require(watch.expired(.901), "A stopped worker cannot use the full deferral without live evidence");
    PlaybackWatchdog unconfirmed(0);
    unconfirmed.observe({WorkerEventKind::started}, 0);
    backlogged.frames = 0;
    unconfirmed.observe(backlogged, .4);
    require(unconfirmed.expired(.5), "Membership backlog cannot certify startup");
    std::cout << "PASS: native startup/playback deadlines, control chatter, stream isolation and bounded rebuilds\n";
}
