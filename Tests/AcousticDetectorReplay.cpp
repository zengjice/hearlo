#include "AcousticDetector.hpp"
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

// Offline parity harness. Input is mono 16kHz native float32; each output row
// contains five float32 probabilities. Span rows preserve analysis coordinates.
int main(int argc, char** argv) {
    try {
        if (argc != 7)
            throw std::invalid_argument("Usage: acoustic-detector-replay MODEL PCM PROBABILITIES SPANS THRESHOLD HOP_SAMPLES");
        const float threshold = std::stof(argv[5]);
        const auto hop = static_cast<uint32_t>(std::stoul(argv[6]));
        if (hop != 160 && hop != 320) throw std::invalid_argument("Hop must be 160 or 320 samples");
        std::ifstream input(argv[2], std::ios::binary);
        std::ofstream probabilities(argv[3], std::ios::binary);
        std::ofstream spans(argv[4]);
        if (!input || !probabilities || !spans) throw std::runtime_error("Cannot open replay input/output");
        probabilities.exceptions(std::ios::badbit | std::ios::failbit);
        spans.exceptions(std::ios::badbit | std::ios::failbit);
        spans << std::setprecision(9);
        hearlo::AcousticDetector detector(argv[1], threshold, std::pow(10.f, -18.f / 20));
        std::array<float, 320> samples{};
        uint64_t frames = 0, decisions = 0;
        const auto started = std::chrono::steady_clock::now();
        while (input.read(reinterpret_cast<char*>(samples.data()), hop * sizeof(float)) || input.gcount()) {
            if (input.gcount() != static_cast<std::streamsize>(hop * sizeof(float)))
                throw std::runtime_error("Truncated PCM packet");
            const auto result = detector.process(samples.data(), hop);
            for (uint32_t i = 0; i < result.count; ++i) {
                const auto& frame = result.frames[i];
                probabilities.write(reinterpret_cast<const char*>(frame.probabilities.data()),
                                    frame.probabilities.size() * sizeof(float));
                if (frame.span) {
                    spans << frame.span->startSample << '\t' << frame.span->endSample << '\t' << frame.span->gain << '\n';
                    ++decisions;
                }
                ++frames;
            }
        }
        if (!input.eof() || !frames) throw std::runtime_error("PCM input could not be read completely");
        probabilities.close();
        spans.close();
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::cout << "{\"frames\":" << frames << ",\"spans\":" << decisions
                  << ",\"next_sample\":" << detector.nextSample() << ",\"wall_seconds\":" << seconds << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
