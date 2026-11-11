#include "Raw10Worker.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <mach/mach.h>
#include <stdexcept>

void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
uint64_t residentBytes() {
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    require(task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS,
            "Unable to read memory usage");
    return info.resident_size;
}
void same(const hearlo::Raw10Batch& a, const hearlo::Raw10Batch& b) {
    require(a.count == b.count, "State reset changed frontend count");
    for (uint32_t k = 0; k < a.count; ++k) {
        const auto& x = a.frames[k]; const auto& y = b.frames[k];
        require(x.features == y.features && x.logits == y.logits, "Dirty reset changed model/frontend output");
        require(x.hasSourceCell == y.hasSourceCell && x.sourceStart == y.sourceStart && x.sourceEnd == y.sourceEnd,
                "Reset changed source coordinates");
        require(x.decision.permitted == y.decision.permitted && x.decision.positive == y.decision.positive &&
                bool(x.decision.span) == bool(y.decision.span), "Reset retained old controller state");
    }
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected Raw10 model path");
        hearlo::Raw10Worker dirty(argv[1]), clean(argv[1]);
        std::array<float, 80> audio{};
        for (size_t k = 0; k < audio.size(); ++k) audio[k] = .1f * std::sin(float(k) * .13f);
        require(dirty.process(1, 1, 0, audio.data(), 80).count == 0, "Worker must default off");
        dirty.setEnabled(true); clean.setEnabled(true);
        for (uint64_t i = 0; i < 80; ++i) dirty.process(9, 7, 80 + i * 80, audio.data(), 80);
        uint64_t epoch = 9, generation = 7;
        for (unsigned mode = 0; mode < 4; ++mode) {
            uint64_t origin = dirty.nextSample();
            if (mode == 0) ++epoch;
            if (mode == 1) ++generation;
            if (mode == 2) origin += 240;
            if (mode == 3) origin = 0;
            clean.reset(epoch, generation, origin);
            for (uint64_t i = 0; i < 100; ++i) {
                same(dirty.process(epoch, generation, origin + i * 80, audio.data(), 80),
                     clean.process(epoch, generation, origin + i * 80, audio.data(), 80));
                require(dirty.retainedFeatureFrames() == 0, "Consumed frontend frames retained");
            }
        }
        dirty.setEnabled(false);
        auto next = dirty.nextSample();
        for (unsigned k = 0; k < 20; ++k) {
            require(dirty.process(epoch, generation, next, audio.data(), 80).count == 0, "Disabled worker emitted output");
            next += 80;
        }
        require(dirty.featureFrames() == 0, "Disabled worker advanced model");
        dirty.setEnabled(true); clean.reset(epoch, generation, next);
        for (unsigned k = 0; k < 50; ++k) {
            same(dirty.process(epoch, generation, next, audio.data(), 80), clean.process(epoch, generation, next, audio.data(), 80));
            next += 80;
        }
        std::array<float, 320> larger{};
        for (size_t k = 0; k < larger.size(); ++k) larger[k] = .1f * std::sin(float(k) * .13f);
        dirty.reset(20, 1, 0); clean.reset(20, 1, 0);
        for (uint64_t packet = 0; packet < 50; ++packet) {
            const auto batch = clean.process(20, 1, packet * 320, larger.data(), 320);
            hearlo::Raw10Batch collected;
            for (unsigned k = 0; k < 4; ++k) {
                const auto part = dirty.process(20, 1, packet * 320 + k * 80, larger.data() + k * 80, 80);
                for (uint32_t f = 0; f < part.count; ++f) collected.frames[collected.count++] = part.frames[f];
            }
            same(batch, collected);
        }
        dirty.reset(30, 1, 0);
        uint64_t baseline = 0;
        for (uint64_t packet = 0; packet < 120000; ++packet) {
            dirty.process(30, 1, packet * 80, audio.data(), 80);
            require(dirty.retainedFeatureFrames() == 0, "Frontend accumulated consumed frames");
            if (packet == 11999) baseline = residentBytes();
        }
        const auto finalResident = residentBytes();
        require(finalResident <= baseline + 8 * 1024 * 1024, "Ten-minute accelerated stream memory grew by over8MiB");
        std::cout << "PASS: default off, epoch/generation/gap/backward reset, disable/resume,80/320packets;"
                  << " accelerated600s memory=" << baseline << "->" << finalResident << " retained=0\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
