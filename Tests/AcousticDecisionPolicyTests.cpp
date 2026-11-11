#include "AcousticDecisionPolicy.hpp"
#include "../Shared/ProcessingStrength.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
const std::array<float, 5> normal{.9f, .02f, .03f, .03f, .02f};
const std::array<float, 5> um{.02f, .02f, .9f, .03f, .03f};
const std::array<float, 5> uh{.02f, .02f, .03f, .9f, .03f};
}

int main() {
    hearlo::AcousticDecisionPolicy gentle(.8f, hearlo::processingGain(hearlo::ProcessingStrength::gentle));
    hearlo::AcousticDecisionPolicy strong(.8f, hearlo::processingGain(hearlo::ProcessingStrength::strong));
    for (unsigned i = 0; i < 100; ++i) {
        const auto& frame = i % 15 < 4 ? normal : (i % 2 ? um : uh);
        const auto a = gentle.observe(frame), b = strong.observe(frame);
        require(bool(a) == bool(b), "Depth never changes whether a target is detected");
        if (a) require(a->startSample == b->startSample && a->endSample == b->endSample &&
            std::abs(20 * std::log10(a->gain) + 9) < .00001f && std::abs(20 * std::log10(b->gain) + 18) < .00001f,
            "Both depths keep identical boundaries with their specified attenuation");
    }
    hearlo::AcousticDecisionPolicy policy(.8f, .125f);
    require(!policy.observe(normal), "Normal speech has no decision");
    require(!policy.observe(um) && !policy.observe(uh), "Two positive frames cannot trigger attenuation");
    auto span = policy.observe(um);
    require(span && span->startSample == 160 && span->endSample == 640 && span->gain == .125f,
            "Third positive frame confirms the original interval across filler classes");
    for (int frame = 4; frame < 14; ++frame) span = policy.observe(um);
    require(span && span->startSample == 640 && span->endSample == 2240,
            "A long run retains at most the fixed 100ms decision interval");
    require(!policy.observe(normal), "A normal winner ends the streak");
    require(!policy.observe(um) && !policy.observe(um), "A new run requires confirmation again");
    policy.reset();
    require(!policy.observe(um) && !policy.observe(um), "Reset discards old confirmation state");
    span = policy.observe(um);
    require(span && span->startSample == 0 && span->endSample == 480,
            "Reset begins a fresh analysis coordinate system");
    policy.reset(1600);
    require(!policy.observe(um) && !policy.observe(um), "Configuration changes discard confirmation history");
    span = policy.observe(um);
    require(span && span->startSample == 1600 && span->endSample == 2080,
            "A mid-stream reset preserves the supplied analysis position");

    hearlo::AcousticDecisionPolicy conservative(.5f, .125f);
    const std::array<float, 5> mixed{.1f, .1f, .4f, .4f, 0};
    for (int frame = 0; frame < 5; ++frame)
        require(!conservative.observe(mixed), "Filler probabilities are not summed across classes");
    const std::array<float, 5> tied{.5f, 0, .5f, 0, 0};
    for (int frame = 0; frame < 5; ++frame)
        require(!conservative.observe(tied), "A tie with normal speech retains the first class");
    auto invalid = um;
    invalid[0] = std::numeric_limits<float>::quiet_NaN();
    bool rejected = false;
    try { policy.observe(invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Corrupt inference output fails explicitly");
    std::cout << "PASS: causal decision confirmation, bounded intervals, class selection and reset\n";
}
