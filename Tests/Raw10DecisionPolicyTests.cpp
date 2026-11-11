#include "Raw10DecisionPolicy.hpp"
#include <iostream>
#include <stdexcept>

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
std::array<float, 6> scores(bool action, bool onset, bool ending) {
    return {0, action ? 8.f : -8.f, 0, onset ? 8.f : -8.f, 0, ending ? 8.f : -8.f};
}

int main() {
    try {
        hearlo::Raw10DecisionPolicy p;
        for (uint64_t k = 0; k < 5; ++k) {
            const auto out = p.observe(k * 160, (k + 1) * 160, scores(true, k == 0, false));
            require(out.permitted && !out.span, "Shorter than60ms must not weaken audio");
        }
        const auto mature = p.observe(800, 960, scores(true, false, false));
        require(mature.span && mature.span->startSample == 0 && mature.span->endSample == 960, "60ms run did not mature");
        const auto clipped = p.clipToCallback(*mature.span, 1760);
        require(clipped && clipped->startSample == 160 && clipped->endSample == 960, "Callback expiry did not preserve only buffered samples");
        require(!p.clipToCallback(*mature.span, 2560), "Expired audio must remain original");
        require(!p.observe(960, 1120, scores(false, false, false)).permitted, "Break must stop active event");
        require(!p.observe(1120, 1280, scores(true, false, false)).permitted, "Confirmed event must consume onset");

        p.reset();
        require(p.observe(0, 160, scores(true, true, false)).permitted, "Onset did not start provisional event");
        require(!p.observe(160, 320, scores(false, false, false)).permitted, "Provisional break allowed action");
        require(p.observe(320, 480, scores(true, false, false)).permitted, "Unconfirmed break consumed unexpired onset");
        require(!p.observe(480, 640, scores(true, true, true)).permitted, "End must win onset/action ties");
        require(!p.observe(640, 800, scores(true, false, false)).permitted, "End left stale onset");

        p.reset();
        p.observe(0, 160, scores(false, true, false));
        for (uint64_t k = 1; k < 10; ++k) p.observe(k * 160, (k + 1) * 160, scores(false, false, false));
        require(!p.observe(1600, 1760, scores(true, false, false)).permitted, "Onset permit must be halfopen100ms");
        require(p.observe(1760, 1920, scores(true, true, false)).permitted, "Fresh onset did not restart");
        require(!p.observe(2080, 2240, scores(true, false, false)).permitted, "Source gap retained stale event");
        require(!p.observe(0, 160, scores(true, false, false)).permitted, "Backward source jump retained stale event");
        std::cout << "PASS:60ms maturity, actual expiry, confirmation consumption, end ties, halfopen permit and gaps\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
