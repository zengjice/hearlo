#include "hearlo/LogMelFeatures.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using Features = hearlo::LogMelFeatures;

void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

std::vector<float> extract(const std::vector<float>& input, const std::vector<uint32_t>& chunks) {
    Features features;
    std::vector<float> result(input.size() / Features::hop * Features::bins);
    uint32_t offset = 0, rows = 0;
    size_t step = 0;
    while (offset < input.size()) {
        const auto count = std::min(chunks[step++ % chunks.size()], static_cast<uint32_t>(input.size()) - offset);
        const auto capacity = features.outputCapacityFor(count);
        uint32_t written = 0;
        require(features.process(input.data() + offset, count, result.data() + rows * Features::bins,
                                  capacity, written), "Exact row capacity accepts input");
        require(written == capacity, "Capacity predicts output rows including pending input");
        rows += written;
        offset += count;
    }
    require(rows == input.size() / Features::hop, "Incomplete tail emits no invented future samples");
    return result;
}

void chunksAndCausality() {
    std::vector<float> input(16000 + 53);
    for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(.2 * std::sin(i * .31) + .1 * std::cos(i * .07));
    const auto original = input;
    const auto whole = extract(input, {static_cast<uint32_t>(input.size())});
    require(whole == extract(input, {0, 1, 13, 86, 160, 320, 511}) && original == input,
            "Arbitrary chunks are bit-identical and leave input unchanged");
    require(whole == extract(input, {1}), "Single samples preserve frame boundaries");
    constexpr uint32_t cutoff = 8007;
    std::fill(input.begin() + cutoff, input.end(), .8f);
    const auto changed = extract(input, {86});
    require(std::equal(whole.begin(), whole.begin() + cutoff / Features::hop * Features::bins, changed.begin()),
            "Changing future PCM cannot change an already available feature row");
}

void resetAndCapacity() {
    Features features;
    std::vector<float> input(320, .2f), output(80, 42.f);
    uint32_t written = 99;
    require(features.process(nullptr, 0, nullptr, 0, written) && written == 0, "Empty input is a no-op");
    require(features.process(input.data(), 159, nullptr, 0, written) && written == 0,
            "Partial window is buffered without touching output");
    const auto count = std::numeric_limits<uint32_t>::max();
    require(features.outputCapacityFor(count) == (static_cast<uint64_t>(count) + 159) / Features::hop,
            "Capacity calculation does not overflow at maximum input size");
    require(!features.process(input.data() + 159, 161, output.data(), 1, written) && written == 0 && output[0] == 42.f,
            "Short capacity consumes neither partial history nor new input or destination");
    require(features.process(input.data() + 159, 161, output.data(), 2, written) && written == 2 &&
            output == extract(input, {320}), "Retry after capacity failure preserves exact state");
    require(features.process(input.data(), 37, nullptr, 0, written), "Add a partial hop before reset");
    features.reset();
    std::fill(input.begin(), input.end(), 0);
    require(features.outputCapacityFor(159) == 0 && features.process(input.data(), 320, output.data(), 2, written) && written == 2,
            "Reset clears partial hop and window history");
    for (const auto value : output) require(std::abs(value - std::log(1e-8f)) < 1e-6f,
                                            "Silence uses the fixed log floor without old audio leaking");
}
}

int main() {
    chunksAndCausality();
    resetAndCapacity();
    std::cout << "Log-Mel streaming tests passed\n";
}
