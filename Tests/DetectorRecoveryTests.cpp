#include "DetectorRecovery.hpp"
#include "DetectorWarmup.hpp"
#include <cstdlib>
#include <iostream>

void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

int main() {
    using hearlo::RecoveryPhase;
    hearlo::DetectorRecovery recovery;
    recovery.reset(true, 1);
    recovery.observe(1, true, false, 0);
    recovery.observe(1, true, false, .5);
    require(!recovery.due(.999) && recovery.due(1), "Repeated failures do not postpone the first retry");
    recovery.sent(2);
    recovery.observe(1, true, false, 2);
    require(recovery.phase() == RecoveryPhase::retrying && !recovery.due(20), "Old revisions cannot schedule another retry");
    recovery.observe(2, false, true, 3);
    recovery.observe(2, true, false, 4);
    require(!recovery.due(8.999) && recovery.due(9), "Second retry waits five seconds after its failure");
    recovery.sent(3);
    recovery.observe(3, false, true, 10);
    recovery.observe(3, true, false, 11);
    require(recovery.phase() == RecoveryPhase::exhausted && !recovery.due(1000), "Successful restarts never replenish the retry budget");
    recovery.reset(true, 4);
    recovery.observe(3, true, false, 12);
    require(recovery.phase() == RecoveryPhase::idle, "Manual resume ignores the previous failed configuration");
    recovery.observe(4, true, false, 13);
    recovery.cancel();
    recovery.observe(4, true, false, 14);
    require(!recovery.due(1000), "Pause or UI disconnect cancels pending recovery");
    recovery.reset(false, 5);
    recovery.observe(5, true, false, 20);
    require(!recovery.due(1000), "Original-only startup does not recover a detector");
    recovery.reset(true, 1, 2);
    recovery.observe(1, true, false, 30);
    require(recovery.phase() == RecoveryPhase::exhausted && !recovery.due(1000), "Output switching carries the spent retry budget");

    hearlo::DetectorWarmup warmup;
    for (uint64_t first = 0; first < 1280; first += 320)
        require(!warmup.observe(1, 1, first, first + 320), "Recovery retains original gain before 100ms completes");
    require(warmup.observe(1, 1, 1280, 1600), "Five contiguous 20ms replies establish warmup");
    require(!warmup.observe(1, 2, 0, 320), "A new analysis generation must warm up independently");
    require(!warmup.observe(2, 2, 320, 640), "A new stream cannot inherit previous stability");
    require(!warmup.observe(2, 2, 800, 1120), "A sample discontinuity restarts the stability window");
    require(!warmup.observe(2, 2, 1120, 1000), "An invalid interval cannot count toward stability");
    hearlo::DetectorWarmup tenMilliseconds;
    for (uint64_t first = 0; first < 1440; first += 160)
        require(!tenMilliseconds.observe(1, 1, first, first + 160), "Warmup measures audio duration, not reply count");
    require(tenMilliseconds.observe(1, 1, 1440, 1600), "Ten 10ms replies also establish 100ms stability");
}
