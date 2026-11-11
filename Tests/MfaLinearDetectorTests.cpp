#include "MfaLinearDetector.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }

int main(int argc, char** argv) {
    try {
        require(argc == 2 || argc == 4, "Expected model, optionally PCM Float32 and logits output");
        const auto threshold = static_cast<float>(hearlo::MfaLinearDetector::acceptancePoint);
        hearlo::MfaLinearDetector detector(argv[1], threshold, .12589254f);
        if (argc == 4) {
            std::ifstream input(argv[2], std::ios::binary);
            std::ofstream output(argv[3], std::ios::binary);
            require(input.good() && output.good(), "Unable to open replay files");
            std::array<float, 320> pcm{};
            uint64_t frames = 0, spans = 0;
            while (input.read(reinterpret_cast<char*>(pcm.data()), sizeof(pcm))) {
                const auto batch = detector.process(pcm.data(), pcm.size());
                for (uint32_t i = 0; i < batch.count; ++i) {
                    output.write(reinterpret_cast<const char*>(batch.frames[i].logits.data()), 6*sizeof(float));
                    ++frames;
                    spans += batch.frames[i].span.has_value();
                }
            }
            require(input.eof() && output.good(), "Replay read/write failed");
            std::cout << "frames=" << frames << " spans=" << spans << " next_sample=" << detector.nextSample() << '\n';
            return 0;
        }
        std::array<float, 320> audio{};
        for (unsigned i = 0; i < 300; ++i) {
            const auto batch = detector.process(audio.data(), audio.size());
            for (unsigned f = 0; f < batch.count; ++f)
                require(!batch.frames[f].span, "Six-second zero input must preserve original audio");
        }
        std::vector<std::array<float, 6>> reference;
        for (uint32_t hop : {160u, 320u}) {
            for (uint64_t origin : {0u, 8320u}) {
                detector.reset(origin);
                unsigned frame = 0;
                for (uint64_t first = 0; first < 6400; first += hop) {
                    for (uint32_t i = 0; i < hop; ++i) audio[i] = .1f*std::sin(float(first+i)*.13f);
                    const auto batch = detector.process(audio.data(), hop);
                    require(detector.nextSample() == origin+first+hop, "Capture clock changed");
                    for (uint32_t f = 0; f < batch.count; ++f, ++frame) {
                        const auto& value = batch.frames[f];
                        require(value.sourceStart == origin+frame*160 && value.sourceEnd == value.sourceStart+160,
                                "Source frame clock changed");
                        if (hop == 160 && origin == 0) reference.push_back(value.logits);
                        else for (size_t k = 0; k < 6; ++k)
                            require(std::abs(value.logits[k]-reference.at(frame)[k]) < 1e-6,
                                    "Packet grouping or reset changed inference");
                        if (value.span) require(value.span->startSample >= origin &&
                            value.span->endSample <= detector.nextSample(), "Invalid source decision interval");
                    }
                }
                require(frame == 36, "Unexpected right-context source frame count");
            }
        }
        const auto next = detector.nextSample();
        detector.configure(threshold, .3548134f);
        require(detector.nextSample() == next, "Strength change advanced capture");
        bool rejected = false;
        try { detector.configure(.8f, .12589254f); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected && detector.nextSample() == next, "Point changed or invalid config changed state");
        audio[0] = std::numeric_limits<float>::quiet_NaN();
        rejected = false;
        try { detector.process(audio.data(), audio.size()); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected && detector.nextSample() == next, "Invalid PCM advanced capture");
        std::cout << "PASS: zero bypass, packet grouping, reset, capture/source clocks, strength and invalid input\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
