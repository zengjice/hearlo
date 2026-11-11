#include "DetectorPacketBuffer.hpp"
#include <cstdlib>
#include <iostream>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
hearlo::AnalysisChunk chunk(uint64_t epoch, uint64_t generation, uint64_t first, uint32_t count, float bias = 0) {
    hearlo::AnalysisChunk result{};
    result.streamEpoch = epoch;
    result.generation = generation;
    result.firstSample = first;
    result.frames = count;
    for (uint32_t i = 0; i < count; ++i) result.samples[i] = static_cast<float>(first + i) + bias;
    return result;
}
}

int main() {
    hearlo::DetectorPacketBuffer buffer;
    uint64_t first = 0, packets = 0;
    for (uint32_t i = 0; i < 100; ++i) {
        const uint32_t size = i % 3 == 0 ? 86 : 85;
        buffer.append(chunk(3, 1, first, size));
        first += size;
        if (!buffer.ready()) continue;
        const auto packet = buffer.take();
        require(packet.streamEpoch == 3 && packet.generation == 1 && packet.firstSample == packets * 320,
                "Uneven analysis chunks preserve packet identity and source position");
        for (uint32_t j = 0; j < packet.samples.size(); ++j)
            require(packet.samples[j] == static_cast<float>(packets * 320 + j), "Packet assembly neither loses nor duplicates samples");
        ++packets;
    }
    require(packets == first / 320, "Only complete 20ms packets are emitted");
    for (uint32_t i = 0; i < 4; ++i) buffer.append(chunk(3, 2, i * 80, 80, 10000));
    auto fresh = buffer.take();
    require(fresh.generation == 2 && fresh.firstSample == 0, "A gap discards the old partial tail");
    for (uint32_t i = 0; i < 320; ++i)
        require(fresh.samples[i] == 10000.f + i, "No old PCM crosses a generation change");

    buffer.append(chunk(3, 2, 320, 80));
    for (uint32_t i = 0; i < 4; ++i) buffer.append(chunk(4, 1, 1600 + i * 80, 80));
    fresh = buffer.take();
    require(fresh.streamEpoch == 4 && fresh.generation == 1 && fresh.firstSample == 1600,
            "A new route starts at its supplied analysis position");
    for (uint32_t i = 0; i < 320; ++i) require(fresh.samples[i] == 1600.f + i, "A route reset preserves the new PCM only");

    bool rejected = false;
    try { buffer.append(chunk(4, 1, 2000, 80)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "A discontinuity with an unchanged generation fails explicitly");
    buffer.reset();
    for (uint32_t i = 0; i < 4; ++i) buffer.append(chunk(8, 1, i * 80, 80));
    rejected = false;
    try { buffer.append(chunk(8, 1, 320, 80)); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && buffer.ready(), "Unread complete packets cannot accumulate into an unbounded queue");
    std::cout << "PASS: bounded packet assembly, uneven chunk order, gap and route resets\n";
}
