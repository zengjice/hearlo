#include "InputStreamSelection.hpp"
#include "OutputBufferLayout.hpp"
#include <array>
#include <cstdlib>
#include <iostream>

namespace {
void require(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

struct Buffers {
    explicit Buffers(std::initializer_list<AudioBuffer> values)
        : bytes(offsetof(AudioBufferList, mBuffers) + values.size() * sizeof(AudioBuffer)) {
        get()->mNumberBuffers = static_cast<UInt32>(values.size());
        std::copy(values.begin(), values.end(), get()->mBuffers);
    }
    AudioBufferList* get() { return reinterpret_cast<AudioBufferList*>(bytes.data()); }
    std::vector<std::byte> bytes;
};

void invalid(const std::vector<UInt32>& physical, const std::vector<UInt32>& aggregate) {
    try { hearlo::InputStreamSelection::select(physical, aggregate); }
    catch (const std::runtime_error&) { return; }
    require(false, "Ambiguous or missing stereo source must fail before audio starts");
}

void configurationChecks() {
    const auto selection = hearlo::InputStreamSelection::select({1}, {1,2});
    int writes = 0, reads = 0;
    const auto write = [&](UInt32 size, AudioHardwareIOProcStreamUsage* usage) {
        ++writes;
        require(size == offsetof(AudioHardwareIOProcStreamUsage, mStreamIsOn) + 2*sizeof(UInt32), "Full stream map size");
        require(usage->mIOProc == reinterpret_cast<void*>(1) && usage->mNumberStreams == 2,
                "Map belongs to this callback and includes every input stream");
        require(usage->mStreamIsOn[0] == 0 && usage->mStreamIsOn[1] == 1,
                "Disable microphone and retain only the appended source");
    };
    const auto read = [&](UInt32&, AudioHardwareIOProcStreamUsage* usage) {
        ++reads;
        usage->mStreamIsOn[0] = 0; usage->mStreamIsOn[1] = 1;
    };
    selection.configure(reinterpret_cast<void*>(1), write, read);
    require(writes == 1 && reads == 1, "Read back after writing, before IO may start");
    hearlo::InputStreamSelection::select({}, {2}).configure(nullptr, write, read);
    require(writes == 1 && reads == 1, "Output-only routes need no new HAL property calls");
    for (int fault = 0; fault < 6; ++fault) {
        bool rejected = false;
        try {
            selection.configure(reinterpret_cast<void*>(1), write,
                [&](UInt32& size, AudioHardwareIOProcStreamUsage* usage) {
                    if (fault == 0) return;
                    read(size, usage);
                    if (fault == 1) usage->mStreamIsOn[0] = 1;
                    if (fault == 2) usage->mStreamIsOn[1] = 0;
                    if (fault == 3) --usage->mNumberStreams;
                    if (fault == 4) --size;
                    if (fault == 5) throw std::runtime_error("HAL read failure");
                });
        } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "Missing, malformed or rejected HAL confirmation must prevent startup");
    }
    const auto oldReads = reads;
    bool rejected = false;
    try {
        selection.configure(reinterpret_cast<void*>(1),
            [](UInt32, AudioHardwareIOProcStreamUsage*) { throw std::runtime_error("HAL set failure"); }, read);
    } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && reads == oldReads, "Failed write cannot proceed to verification or startup");
}
}

int main() {
    using hearlo::InputStreamSelection;
    configurationChecks();
    std::array<float, 4> stereo{.1f, -.2f, .3f, -.4f};
    std::array<float, 4> result{};
    hearlo::OutputBufferLayout mono{1}, stereoOutput{2};
    std::array<float,2> monoPCM{};
    Buffers monoBuffer{{1,sizeof(monoPCM),monoPCM.data()}};
    require(mono.frames(monoBuffer.get(),2)==2 && mono.writeStereo(stereo.data(),monoBuffer.get(),2) &&
            monoPCM == std::array<float,2>{.5f*stereo[0]+.5f*stereo[1],.5f*stereo[2]+.5f*stereo[3]},
            "Mono headset receives both stereo source channels at unchanged peak bound");
    require(!stereoOutput.frames(monoBuffer.get(),2), "Channel changes require route rebuild");
    std::array<float,2> outputLeft{},outputRight{};
    Buffers outputSplit{{1,sizeof(outputLeft),outputLeft.data()},{1,sizeof(outputRight),outputRight.data()}};
    require(stereoOutput.writeStereo(stereo.data(),outputSplit.get(),2) &&
            outputLeft==std::array<float,2>{stereo[0],stereo[2]} && outputRight==std::array<float,2>{stereo[1],stereo[3]},
            "Stereo device channel order remains unchanged");
    outputSplit.get()->mBuffers[1].mDataByteSize-=sizeof(float);
    outputLeft.fill(7);outputRight.fill(7);
    require(!stereoOutput.writeStereo(stereo.data(),outputSplit.get(),2) && outputLeft[0]==7 && outputRight[0]==7,
            "Mismatched buffer lengths fail before output writes");
    monoBuffer.get()->mBuffers[0].mDataByteSize=7;
    require(!mono.frames(monoBuffer.get(),2), "Partial PCM samples are not read as complete frames");
    Buffers plain{{2, sizeof(stereo), stereo.data()}};
    Buffers deviceStereo{{2,sizeof(result),result.data()}};
    require(stereoOutput.writeStereo(stereo.data(),deviceStereo.get(),2) && result==stereo,
            "Interleaved stereo output remains bit exact");
    require(InputStreamSelection::select({}, {2}).copyStereo(plain.get(), result.data(), 2) && result == stereo,
            "Existing output-only route preserves stereo PCM");

    Buffers duplex{{1, 8, reinterpret_cast<void*>(1)}, {2, sizeof(stereo), stereo.data()}};
    auto selection = InputStreamSelection::select({1}, {1, 2});
    require(selection.first == 1 && selection.count == 2, "Exclude physical microphone stream");
    require(selection.copyStereo(duplex.get(), result.data(), 2) && result == stereo,
            "Never dereference physical microphone input, even if HAL supplies non-null data");
    duplex.get()->mBuffers[0].mData = nullptr;
    require(selection.copyStereo(duplex.get(), result.data(), 2) && result == stereo,
            "Disabled physical input buffers do not change tap PCM");

    std::array<float, 2> left{.1f, .3f}, right{-.2f, -.4f};
    Buffers split{{1, 0, nullptr}, {1, sizeof(left), left.data()}, {1, sizeof(right), right.data()}};
    selection = InputStreamSelection::select({1}, {1, 1, 1});
    require(selection.copyStereo(split.get(), result.data(), 2) && result == stereo,
            "Split tap streams preserve left/right order");
    split.get()->mBuffers[2].mDataByteSize -= sizeof(float);
    result.fill(7);
    require(!selection.copyStereo(split.get(), result.data(), 2) && result == std::array<float, 4>{7,7,7,7},
            "Truncated tap input fails before any output writes");
    split.get()->mBuffers[2].mDataByteSize = sizeof(right);
    split.get()->mBuffers[2].mData = nullptr;
    require(!selection.copyStereo(split.get(), result.data(), 2), "Missing enabled stream cannot become silence");
    require(!selection.copyStereo(nullptr, result.data(), 2), "Missing input fails");
    require(!selection.copyStereo(plain.get(), result.data(), 2), "Changed stream count fails");
    split.get()->mBuffers[2].mData = right.data();
    split.get()->mBuffers[2].mNumberChannels = 0;
    require(!selection.copyStereo(split.get(), result.data(), 2), "Changed channel layout fails");

    Buffers multiple{{2, 0, nullptr}, {1, 0, nullptr}, {2, sizeof(stereo), stereo.data()}};
    require(InputStreamSelection::select({2,1}, {2,1,2}).copyStereo(multiple.get(), result.data(), 2) && result == stereo,
            "All physical input streams are excluded");
    invalid({}, {}); invalid({1}, {1}); invalid({1}, {2,2}); invalid({}, {1});
    invalid({}, {3}); invalid({1}, {1,0,2}); invalid({}, {2,2});
    std::cout << "Input stream selection and PCM isolation checks passed\n";
}
