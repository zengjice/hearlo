#include "Raw10ServiceAdapter.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected Raw10 model path");
        hearlo::Raw10ServiceAdapter service(argv[1], .995f, .12589254f);
        hearlo::Raw10Worker reference(argv[1]); reference.setEnabled(true);
        std::array<float, 320> audio{};
        for (size_t k = 0; k < audio.size(); ++k) audio[k] = .1f * std::sin(float(k) * .13f);
        uint64_t checked = 0;
        for (const uint32_t hop : {160u,320u}) {
            for (const uint64_t origin : {0u,8320u}) {
                service.reset(origin); reference.reset(1,1,origin);
                for (uint64_t k = 0; k < 100; ++k) {
                    const auto actual = service.process(audio.data(), hop);
                    const auto expected = reference.process(1,1,origin+k*hop,audio.data(),hop);
                    require(actual.count == expected.count, "Adapter changed source frame count");
                    require(service.nextSample() == origin+(k+1)*hop, "RPC nextSample must track capture, not source output");
                    for (uint32_t f = 0; f < actual.count; ++f) {
                        const auto& a = actual.frames[f].span; const auto& b = expected.frames[f].decision.span;
                        require(bool(a) == bool(b), "Adapter changed decision");
                        if (a) require(a->startSample == b->startSample && a->endSample == b->endSample && a->gain == b->gain,
                                       "Adapter changed source interval or gain");
                        ++checked;
                    }
                }
            }
        }
        const auto next = service.nextSample();
        for (const auto config : {std::array<float,2>{.8f,.12589254f},std::array<float,2>{.995f,.3548134f}}) {
            bool rejected = false;
            try { service.configure(config[0],config[1]); } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected && service.nextSample() == next, "Unsupported configuration was accepted or advanced capture");
        }
        service.configure(.995f,.12589254f);
        require(service.nextSample() == next, "Configuration reset capture clock");
        std::cout << "PASS: " << checked << " source frames;160/320packets,source-only spans,capture clock,reset,config rejection\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
