#include "Raw10Worker.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
template<class T> void write(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}
uint64_t callbackSample(double ready) {
    uint64_t tick = static_cast<uint64_t>(std::ceil(ready * 200));
    while (double(tick) / 200 < ready) ++tick;
    while (tick && double(tick - 1) / 200 >= ready) --tick;
    return tick * 80;
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 6 && argc != 7) throw std::invalid_argument("Expected model.onnx audio.f32 output.bin logical|paced detail0|1 [hop80|160|320]");
        const std::string mode = argv[4];
        if (mode != "logical" && mode != "paced") throw std::invalid_argument("Unknown replay clock mode");
        const uint32_t detail = std::stoul(argv[5]);
        const uint32_t hop = argc == 7 ? std::stoul(argv[6]) : 80;
        if (hop != 80 && hop != 160 && hop != 320) throw std::invalid_argument("Invalid Raw10 packet size");
        if (detail > 1 || std::filesystem::exists(argv[3])) throw std::invalid_argument("Invalid detail or existing output");
        std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
        if (!input || input.tellg() <= 0 || uint64_t(input.tellg()) % sizeof(float))
            throw std::runtime_error("Expected nonempty Float32 PCM file");
        std::vector<float> audio(static_cast<size_t>(input.tellg()) / sizeof(float));
        input.seekg(0);
        input.read(reinterpret_cast<char*>(audio.data()), static_cast<std::streamsize>(audio.size() * sizeof(float)));
        if (!input) throw std::runtime_error("PCM read failed");
        hearlo::Raw10Worker worker(argv[1]);
        worker.setEnabled(true);
        worker.reset(1, 1, 0);
        std::ofstream output(argv[3], std::ios::binary);
        const uint32_t magic = 0x30315248;
        uint64_t frameCount = 0, commandCount = 0;
        write(output, magic); write(output, detail); write(output, frameCount);
        const auto origin = Clock::now();
        for (uint64_t offset = 0; offset < audio.size(); offset += hop) {
            const auto count = static_cast<uint32_t>(std::min<uint64_t>(hop, audio.size() - offset));
            const uint64_t captured = offset + count;
            if (mode == "paced") std::this_thread::sleep_until(origin + std::chrono::duration<double>(double(captured) / 16000));
            const auto started = Clock::now();
            const auto batch = worker.process(1, 1, offset, audio.data() + offset, count);
            const auto ended = Clock::now();
            if (worker.retainedFeatureFrames()) throw std::runtime_error("Consumed frontend frames retained");
            for (uint32_t k = 0; k < batch.count; ++k) {
                const auto& frame = batch.frames[k];
                const double ready = mode == "logical" ? double(captured) / 16000 + .005 : std::chrono::duration<double>(Clock::now() - origin).count();
                const uint64_t callback = callbackSample(ready);
                const auto span = frame.decision.span ? hearlo::Raw10DecisionPolicy::clipToCallback(*frame.decision.span, callback) : std::nullopt;
                const double returned = mode == "logical" ? ready : std::chrono::duration<double>(Clock::now() - origin).count();
                const double packetWall = std::chrono::duration<double>(ended - started).count();
                write(output, frame.featureIndex); write(output, frame.sourceStart); write(output, frame.sourceEnd);
                write(output, captured); write(output, callback);
                for (const bool flag : {frame.hasSourceCell, frame.decision.permitted, frame.decision.positive, bool(span)})
                    write(output, static_cast<uint8_t>(flag));
                write(output, span ? span->startSample : uint64_t(0));
                write(output, span ? span->endSample : uint64_t(0));
                write(output, ready); write(output, returned); write(output, packetWall);
                output.write(reinterpret_cast<const char*>(frame.features.data()), sizeof(float) * frame.features.size());
                output.write(reinterpret_cast<const char*>(frame.logits.data()), sizeof(float) * frame.logits.size());
                if (detail) {
                    output.write(reinterpret_cast<const char*>(worker.normalizedCache().data()), sizeof(float) * 320);
                    output.write(reinterpret_cast<const char*>(worker.hidden().data()), sizeof(float) * 32);
                }
                if (span) ++commandCount;
                ++frameCount;
            }
        }
        output.seekp(8);
        write(output, frameCount);
        output.close();
        if (!output) throw std::runtime_error("Trace write failed");
        std::cout << "PASS frames=" << frameCount << " commands=" << commandCount
                  << " retained=" << worker.retainedFeatureFrames() << " seconds="
                  << std::chrono::duration<double>(Clock::now() - origin).count() << '\n';
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
