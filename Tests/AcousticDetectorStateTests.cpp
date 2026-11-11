#include "AcousticDetector.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected model path");
        hearlo::AcousticDetector single(argv[1], .8f, .12589254f), paired(argv[1], .8f, .12589254f);
        std::array<float, 320> audio{};
        for (uint32_t i = 0; i < audio.size(); ++i) audio[i] = .2f * std::sin(i * .173f);
        for (unsigned i = 0; i < 50; ++i) paired.process(audio.data(), 320);
        uint64_t compared = 0;
        for (const uint64_t origin : {8320u, 0u, 16000u}) {
            single.reset(origin); paired.reset(origin);
            bool nonWarmupProbability = false;
            for (uint32_t packet = 0; packet < 80; ++packet) {
                if (packet == 45) single.configure(.95f, .5f);
                for (uint32_t i = 0; i < audio.size(); ++i)
                    audio[i] = .1f * std::sin((i + packet * 320) * .063f) + .03f * std::cos(i * .21f);
                const auto pair = paired.process(audio.data(), 320);
                require(pair.count == 2, "20ms must produce two frames");
                for (uint32_t i = 0; i < 2; ++i) {
                    const auto one = single.process(audio.data() + 160 * i, 160);
                    require(one.count == 1, "10ms must produce one frame");
                    const auto& frame = one.frames[0];
                    require(frame.probabilities == pair.frames[i].probabilities, "Packet size or policy configuration changed inference history");
                    require(frame.endSample == origin + (packet * 2 + i + 1) * 160, "Reset changed source timeline");
                    if (packet * 2 + i < 62)
                        require(frame.probabilities == std::array<float, 5>{0,1,0,0,0} && !frame.span, "Warmup emitted a model decision");
                    else if (frame.probabilities != std::array<float, 5>{0,1,0,0}) nonWarmupProbability = true;
                    ++compared;
                }
            }
            require(nonWarmupProbability, "Test never exercised actual model probabilities");
            require(single.nextSample() == paired.nextSample(), "Final timelines differ");
        }
        std::cout << "PASS: " << compared << " frames; dirty reset, warmup, packet sizes, policy change and timeline\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
