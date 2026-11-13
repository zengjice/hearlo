#include "QwenDetector.hpp"
#include "hearlo/AnalysisResampler.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

std::ofstream queries;

void captureLogits(int64_t end, int64_t first, const std::vector<int64_t>& cells,
                   const std::vector<int64_t>& indices, const float* logits) {
    for (size_t n = 0; n < cells.size(); ++n) {
        queries << end << ',' << cells[n] << ',' << first;
        for (size_t k = 0; k < 3; ++k) {
            const auto j = indices[n * 3 + k];
            queries << ',' << logits[2*j] << ',' << logits[2*j+1];
        }
        queries << '\n';
    }
    if (!queries) throw std::runtime_error("Logit write failed");
}

int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::runtime_error("model-dir stereo-f32 leading-source-zeros phase-tsv output-dir");
        const std::filesystem::path output(argv[5]);
        std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
        const auto bytes = input.tellg();
        if (bytes <= 0 || bytes % 8) throw std::runtime_error("Invalid stereo PCM");
        const int leading = std::stoi(argv[3]);
        if (leading < 0 || leading > 2) throw std::runtime_error("Invalid FIR phase");
        std::vector<float> raw(size_t(bytes)/4 + leading*2, 0);
        input.seekg(0); input.read(reinterpret_cast<char*>(raw.data()+leading*2), bytes);
        if (!input) throw std::runtime_error("PCM read failed");
        hearlo::AnalysisResampler resampler(2); resampler.reset(1);
        std::vector<float> pcm(resampler.outputCapacityFor(uint32_t(raw.size()/2)));
        uint32_t written = 0;
        if (!resampler.process(raw.data(), uint32_t(raw.size()/2), pcm.data(), uint32_t(pcm.size()), written))
            throw std::runtime_error("Resampling failed");
        pcm.resize(written);
        std::ofstream audio(output/"analysis16.f32", std::ios::binary);
        audio.write(reinterpret_cast<const char*>(pcm.data()), pcm.size()*4); audio.close();
        hearlo::QwenDetector detector(argv[1], 0.12589254f);
        std::cout << "backend=" << detector.backend() << std::endl;
        std::ifstream phases(argv[4]); std::string line;
        while (std::getline(phases, line)) {
            std::istringstream fields(line); std::string key; int prefix;
            if (!(fields >> key >> prefix) || prefix < 0 || prefix >= 32000) throw std::runtime_error("Invalid phase row");
            auto directory = output/key;
            if (!std::filesystem::create_directory(directory)) throw std::runtime_error("Refusing to overwrite capture");
            std::vector<float> aligned(prefix, 0); aligned.insert(aligned.end(), pcm.begin(), pcm.end());
            queries.open(directory/"queries.csv"); queries << std::setprecision(17);
            std::ofstream calls(directory/"calls.csv"); calls << std::setprecision(17);
            detector.reset(0); uint64_t commands = 0;
            const auto started = std::chrono::steady_clock::now();
            for (size_t a = 0; a+320 <= aligned.size(); a+=320) {
                auto before = std::chrono::steady_clock::now();
                auto batch = detector.process(aligned.data()+a, 320);
                auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-before).count();
                if (detector.nextSample() != a+320) throw std::runtime_error("Clock mismatch");
                uint32_t accepted = 0;
                for (uint32_t k=0; k<batch.count; ++k) accepted += bool(batch.frames[k].span);
                commands += accepted;
                calls << a+320 << ',' << us << ',' << batch.count << ',' << accepted << '\n';
            }
            queries.close(); calls.close();
            if (!queries || !calls) throw std::runtime_error("Capture output failed");
            std::cout << key << " commands=" << commands << " seconds="
                      << std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count() << std::endl;
        }
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << std::endl; return 1; }
}
