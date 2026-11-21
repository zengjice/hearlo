#include "signalsmith-stretch.h"
#include <array>
#include <cstdio>

int main() {
    constexpr int samples = 320, rate = 16000;
    signalsmith::stretch::SignalsmithStretch<float> effect(1234);
    effect.configure(1, 640, 160);
    effect.setTransposeSemitones(-2);
    effect.setFormantSemitones(-1, true);
    effect.setFormantBase(175.f/rate);
    if (effect.inputLatency() + effect.outputLatency() != 640) return 1;
    std::array<std::array<float, samples>,1> input{}, output{};
    while (std::fread(input[0].data(), sizeof(float), samples, stdin) == samples) {
        effect.process(input, samples, output, samples);
        if (std::fwrite(output[0].data(), sizeof(float), samples, stdout) != samples) return 2;
    }
    return std::ferror(stdin) ? 3 : 0;
}
