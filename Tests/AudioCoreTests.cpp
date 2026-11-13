#include "hearlo/DelayLine.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>
#include <utility>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

void passthrough() {
    constexpr uint32_t delay = 4800;
    hearlo::DelayLine line(48000, 2, delay);
    line.reset(1, 1);
    std::vector<float> input(30000 * 2), output(input.size());
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(static_cast<float>(i) * 0.031f);
    uint32_t offset = 0;
    const uint32_t sizes[] = {1, 127, 256, 480, 1024, 17};
    size_t step = 0;
    while (offset < 30000) {
        auto count = std::min(sizes[step++ % 6], 30000 - offset);
        line.process(input.data() + offset * 2, output.data() + offset * 2, count);
        offset += count;
    }
    for (uint32_t frame = 0; frame < 30000; ++frame)
        for (uint32_t c = 0; c < 2; ++c)
            require(output[frame * 2 + c] == (frame < delay ? 0.0f : input[(frame - delay) * 2 + c]),
                    "Bypass preserves every sample across variable block sizes and wraparound");
    require(line.statistics().playedFrames == 25200, "Playback advances without detector results");
}

void attenuationAndBoundaries() {
    hearlo::DelayLine line(48000, 2, 100, 5, 10);
    line.setEnabled(true);
    line.reset(3, 8);
    std::vector<float> input(400, 0.8f), output(400);
    line.process(input.data(), output.data(), 100);
    require(line.submit({3, 8, 10, 90, 0.25f}), "Queue accepts valid span");
    require(line.submit({3, 8, 20, 80, 0.5f}), "Queue accepts overlapping span");
    line.process(input.data(), output.data(), 100);
    for (uint32_t i = 0; i < 100; ++i) {
        require(output[i * 2] == output[i * 2 + 1], "Gain preserves stereo balance");
        require(output[i * 2] >= 0.2f && output[i * 2] <= 0.8f, "Overlapping spans never multiply gain");
        if (i < 10 || i >= 90) require(output[i * 2] == 0.8f, "Normal neighboring content is untouched");
    }
    require(output[40 * 2] == 0.2f, "Confirmed center is attenuated");
    require(output[10 * 2] == 0.8f && output[89 * 2] == 0.8f, "Envelope begins and ends at unity");
    line.process(input.data(), output.data(), 100);
    for (uint32_t i = 0; i < 200; ++i) require(output[i] == 0.8f, "No end event needed to restore raw audio");
}

void invalidAndLateResults() {
    hearlo::DelayLine line(48000, 1, 100, 1, 1);
    line.setEnabled(true);
    line.reset(4, 2);
    std::vector<float> input(200, 1.0f), output(200);
    line.process(input.data(), output.data(), 150);
    line.submit({3, 2, 100, 140, 0.1f});
    line.submit({4, 1, 100, 140, 0.1f});
    line.submit({4, 2, 100, 151, 0.1f});
    line.submit({4, 2, 100, 100, 0.1f});
    line.submit({4, 2, 100, 140, std::numeric_limits<float>::quiet_NaN()});
    line.submit({4, 2, 0, 40, 0.1f});
    line.submit({4, 2, 40, 80, 0.1f});
    line.process(input.data(), output.data(), 100);
    const auto stats = line.statistics();
    require(stats.rejectedSpans == 5 && stats.expiredSpans == 1 && stats.acceptedSpans == 1,
            "Invalid revisions, epochs, future and expired intervals are rejected");
    require(stats.staleStreamSpans == 1 && stats.staleConfigSpans == 1 && stats.invalidSpans == 3,
            "Expected stale results are distinguished from malformed results");
    require(output[10] < 0.11f, "Partly expired detection still affects the unplayed tail");
    require(output[40] == 1.0f, "Partial detection cannot affect samples after its end");
    line.submit({3, 1, 200, 240, -0.1f});
    line.submit({4, 2, 200, 240, 1.1f});
    line.submit({4, 2, 200, 240, std::numeric_limits<float>::infinity()});
    line.submit({3, 1, 200, 240, 0.1f});
    line.process(input.data(), output.data(), 100);
    const auto classified = line.statistics();
    require(classified.rejectedSpans == 9 && classified.staleStreamSpans == 2 &&
            classified.staleConfigSpans == 1 && classified.invalidSpans == 6,
            "Invalid gains take precedence over stale identity; each rejection has one reason");
    for (uint32_t i = 0; i < 100; ++i)
        require(output[i] == 1.0f, "Rejected malformed and stale results leave the original samples intact");
    line.reset(5, 3);
    const auto cleared = line.statistics();
    require(cleared.rejectedSpans == 0 && cleared.staleStreamSpans == 0 &&
            cleared.staleConfigSpans == 0 && cleared.invalidSpans == 0,
            "A new stream clears every rejection reason");
}

void disablingAndRevision() {
    hearlo::DelayLine line(48000, 1, 100, 1, 10);
    line.setEnabled(true);
    line.reset(1, 1);
    std::vector<float> input(200, 1.0f), output(200);
    line.process(input.data(), output.data(), 100);
    line.submit({1, 1, 0, 100, 0.1f});
    line.process(input.data(), output.data(), 10);
    line.setEnabled(false);
    line.process(input.data(), output.data(), 50);
    for (size_t i = 10; i < 50; ++i) require(output[i] == 1.0f, "Disabling restores raw audio within release window");
    line.setEnabled(true);
    line.setConfigRevision(2);
    line.process(input.data(), output.data(), 40);
    for (size_t i = 0; i < 40; ++i) require(output[i] == 1.0f, "New revision revokes scheduled old gains");
}

void revisionDuringAttenuation() {
    constexpr uint32_t delay = 4800, release = 480;
    hearlo::DelayLine line(48000, 2, delay, 240, release);
    line.setEnabled(true);
    line.reset(1, 1);
    std::vector<float> input(delay * 2), output(input.size());
    for (uint32_t i = 0; i < delay; ++i) {
        input[i * 2] = 1;
        input[i * 2 + 1] = static_cast<float>(i + 1) / delay;
    }
    line.process(input.data(), output.data(), delay);
    line.submit({1, 1, 0, delay, .1f});
    line.process(input.data(), output.data(), release);
    float previous = output[(release - 1) * 2];
    require(std::abs(previous - .1f) < 1e-6, "Revision fixture reaches the attenuation plateau");
    line.setConfigRevision(2);
    line.submit({1, 1, 1000, 2000, .01f});
    line.submit({1, 2, 1200, 2400, .25f});
    line.process(input.data(), output.data(), 3000);
    float maxStep = 0;
    for (uint32_t i = 0; i < release; ++i) {
        maxStep = std::max(maxStep, std::abs(output[i * 2] - previous));
        require(output[i * 2] >= previous, "Revoking an active rule restores gain monotonically");
        previous = output[i * 2];
    }
    std::cout << "Revision plateau max gain step: " << maxStep << '\n';
    require(maxStep <= 1.0f / release + 1e-6f, "Active revision change must not jump directly to unity");
    for (uint32_t i = 0; i < 3000; ++i) {
        const uint32_t source = release + i;
        require(output[i * 2 + 1] == input[source * 2 + 1] * output[i * 2],
                "Revision changes preserve delayed sample order and shared stereo gain");
        if ((i >= release && source < 1200) || source >= 2400)
            require(output[i * 2] == 1, "Old future plans are revoked after the bounded release");
    }
    require(std::abs(output[(1600 - release) * 2] - .25f) < 1e-6, "New revision detections remain effective");
    require(line.statistics().rejectedSpans == 1 && line.statistics().acceptedSpans == 2,
            "Queued old results are rejected while new results are accepted");
    require(line.statistics().capturedFrames == delay + release + 3000 && line.statistics().playedFrames == release + 3000,
            "Revision changes do not restart or extend the fixed playback timeline");
}

void revisionReleaseBoundaries() {
    constexpr uint32_t delay = 4800, release = 480;
    const auto render = [&](bool fragmented) {
        hearlo::DelayLine line(48000, 1, delay, 240, release);
        line.setEnabled(true);
        line.reset(1, 1);
        std::vector<float> input(delay, 1), scratch(delay), result(700);
        line.process(input.data(), scratch.data(), delay);
        line.submit({1, 1, 0, delay, .1f});
        line.process(input.data(), scratch.data(), 480);
        line.setConfigRevision(2);
        line.process(input.data(), result.data(), 100);
        line.setConfigRevision(3);
        line.process(input.data(), scratch.data(), 0);
        line.setConfigRevision(3);
        line.setEnabled(false);
        uint32_t offset = 100;
        const uint32_t sizes[] = {1, 17, 127, 256};
        size_t step = 0;
        while (offset < result.size()) {
            const auto count = std::min(fragmented ? sizes[step++ % 4] : 600u,
                                        static_cast<uint32_t>(result.size()) - offset);
            line.process(input.data(), result.data() + offset, count);
            offset += count;
        }
        float previous = .1f;
        for (size_t i = 0; i < result.size(); ++i) {
            require(result[i] >= previous - 1e-6f && result[i] - previous <= 1.0f / release + 1e-6f,
                    "Repeated revisions and bypass stay continuous");
            if (i >= release - 1) require(result[i] == 1, "Repeated revisions do not extend the original release deadline");
            previous = result[i];
        }
        line.setEnabled(true);
        line.reset(2, 4);
        line.process(input.data(), scratch.data(), delay);
        line.submit({2, 4, 0, delay, .1f});
        line.process(input.data(), scratch.data(), 480);
        line.setConfigRevision(5);
        line.process(input.data(), scratch.data(), 100);
        require(scratch[99] < 1, "Reset fixture is inside an active control release");
        line.reset(3, 6);
        line.process(input.data(), scratch.data(), delay);
        line.process(input.data(), scratch.data(), 700);
        for (size_t i = 0; i < 700; ++i) require(scratch[i] == 1, "New stream has no carried control attenuation");
        return result;
    };
    require(render(false) == render(true), "Control release is independent of callback block sizes");

    hearlo::DelayLine ending(48000, 1, delay, 240, release);
    ending.setEnabled(true);
    ending.reset(1, 1);
    std::vector<float> input(delay, 1), output(delay);
    ending.process(input.data(), output.data(), delay);
    ending.submit({1, 1, 0, 1000, .1f});
    ending.process(input.data(), output.data(), 900);
    float previous = output[899];
    ending.setConfigRevision(2);
    ending.process(input.data(), output.data(), 600);
    for (size_t i = 0; i < 600; ++i) {
        require(output[i] >= previous - 1e-6f && output[i] - previous <= 1.0f / release + 1e-6f,
                "Near the target end, revision release remains continuous");
        if (i >= 100) require(output[i] == 1, "Release cannot attenuate normal content after the revoked target");
        previous = output[i];
    }
}

void smoothWordEnvelope() {
    constexpr uint32_t delay = 4800, attack = 720, release = 1440;
    constexpr float target = .12589254f;
    hearlo::DelayLine line(48000, 2, delay, attack, release);
    line.setEnabled(true); line.reset(1, 1);
    std::vector<float> input(delay * 2, 1), output(input.size());
    line.process(input.data(), output.data(), delay);
    require(line.submit({1, 1, 500, 4000, target}), "Smooth envelope submit");
    line.process(input.data(), output.data(), delay);
    float maximumStep = 0;
    for (uint32_t i = 0; i < delay; ++i) {
        const float gain = output[i * 2];
        require(gain == output[i * 2 + 1] && gain >= target - 1e-6f && gain <= 1,
                "Smooth attenuation remains bounded and preserves stereo balance");
        if (i < 500 || i >= 4000) require(gain == 1, "Word ramps never extend into neighboring samples");
        if (i) maximumStep = std::max(maximumStep, std::abs(gain - output[(i - 1) * 2]));
    }
    require(output[500 * 2] == 1 && output[3999 * 2] == 1, "Both envelope endpoints preserve original gain");
    require(1 - output[501 * 2] < .0001f && 1 - output[3998 * 2] < .0001f,
            "Transition endpoints must ease in and out rather than retain a linear corner");
    require(std::abs(output[1800 * 2] - target) < 1e-6f, "Long confirmed targets retain the selected attenuation depth");
    require(maximumStep <= 1.5f * (1 - target) / attack + 1e-6f, "Smooth envelope has a bounded per-sample slope");

    line.reset(2, 1);
    line.process(input.data(), output.data(), delay);
    line.submit({2, 1, 700, 1200, target});
    line.process(input.data(), output.data(), delay);
    bool attenuated = false;
    for (uint32_t i = 0; i < delay; ++i) {
        if (i < 700 || i >= 1200) require(output[i * 2] == 1, "Short targets cannot acquire a release tail outside their interval");
        else attenuated |= output[i * 2] < 1;
    }
    require(attenuated, "A short target still receives its bounded envelope");
}

void longEnvelopeKeepsFastControlRelease() {
    constexpr uint32_t delay = 4800, controlRelease = 480;
    for (const bool revision : {false, true}) {
        hearlo::DelayLine line(48000, 1, delay, 720, 1440);
        line.setEnabled(true); line.reset(1, 1);
        std::vector<float> input(delay, 1), output(delay);
        line.process(input.data(), output.data(), delay);
        line.submit({1, 1, 200, 4200, .12589254f});
        line.process(input.data(), output.data(), 1000);
        require(output[999] < .13f, "Control fixture starts inside a fully attenuated target");
        if (revision) line.setConfigRevision(2); else line.setEnabled(false);
        line.process(input.data(), output.data(), 800);
        for (uint32_t i = 1; i < 800; ++i)
            require(output[i] >= output[i - 1] - 1e-6f, "Bypass and stale-plan revocation restore monotonically");
        for (uint32_t i = controlRelease; i < 800; ++i)
            require(output[i] == 1, "A longer musical fade must not slow control release beyond10ms plus one sample");
    }
}

void perDecisionRelease() {
    constexpr uint32_t delay=4800, attack=720, shortRelease=384;
    hearlo::DelayLine product(48000,1,delay,attack,1440), reviewed(48000,1,delay,attack,shortRelease);
    product.setEnabled(true);reviewed.setEnabled(true);product.reset(1,1);reviewed.reset(1,1);
    std::vector<float> input(delay,1),a(delay),b(delay);
    product.process(input.data(),a.data(),delay);reviewed.process(input.data(),b.data(),delay);
    // Recorded cadence: one decision, then a batch three ticks later, then one tick later.
    for(uint64_t played=0;played<48000;played+=960) {
        const uint64_t tick=played/960;
        const unsigned count=tick%4==0 ? 1 : tick%4==3 ? 3 : 0;
        for(unsigned j=0;j<count;++j) {
            const uint64_t start=played+1378-(count==3 ? 1920 : 0)+j*960;
            require(product.submit({1,1,start,start+1920,.12589254f,shortRelease}) &&
                    reviewed.submit({1,1,start,start+1920,.12589254f}),"Submit matching incremental decisions");
        }
        product.process(input.data(),a.data(),960);reviewed.process(input.data(),b.data(),960);
        require(std::equal(a.begin(),a.begin()+960,b.begin()),"Per-decision release exactly matches the reviewed constructor policy");
    }
    product.reset(1,2);reviewed.reset(1,2);
    product.process(input.data(),a.data(),delay);
    require(product.submit({1,1,0,1920,.12589254f,shortRelease}),"Queue old policy with old revision");
    product.process(input.data(),a.data(),960);
    require(std::all_of(a.begin(),a.begin()+960,[](float x){return x==1;}),"Old release policy cannot revive a stale decision");
    require(product.statistics().staleConfigSpans==1,"Stale policy retains normal rejection accounting");
}

void continuousWordEnvelope() {
    constexpr uint32_t delay = 4800, attack = 720, release = 1440;
    constexpr uint32_t interval = 960, last = 10 * interval, end = last + 2544;
    constexpr float target = .12589254f;
    auto render = [&](uint32_t quantum) {
        hearlo::DelayLine line(48000, 1, delay, attack, release);
        line.setEnabled(true); line.reset(1, 1);
        std::vector<float> input(delay, 1), scratch(delay), output(end + 480);
        line.process(input.data(), scratch.data(), delay);
        uint32_t cursor = 0;
        while (cursor < output.size()) {
            if (cursor <= last && cursor % interval == 0) {
                require(line.submit({1, 1, cursor, cursor + 2064, target}), "First10ms cell of a complete20ms packet");
                require(line.submit({1, 1, cursor, cursor + 2544, target}), "Second10ms cell of a complete20ms packet");
            }
            const auto next = cursor <= last ? (cursor / interval + 1) * interval : static_cast<uint32_t>(output.size());
            const auto count = std::min({quantum, next - cursor, static_cast<uint32_t>(output.size()) - cursor});
            line.process(input.data(), output.data() + cursor, count);
            cursor += count;
        }
        require(line.statistics().acceptedSpans == 22, "Coalescing preserves command accounting");
        return output;
    };
    const auto gain = render(240);
    require(gain == render(127) && gain == render(1), "Continuous envelope is independent of playback block size");
    for (uint32_t i = 0; i < gain.size(); ++i) {
        float expected = 1;
        if (i < end) {
            const float ramp = std::min({1.0f, static_cast<float>(i) / attack,
                                       static_cast<float>(end - i - 1) / release});
            expected -= (1 - target) * ramp * ramp * (3 - 2 * ramp);
        }
        require(std::abs(gain[i] - expected) < 1e-6f,
                "Timely overlapping cells form one attack and one release without repeated pumping");
    }
}

void lateExtensionAndSeparateEnvelopes() {
    constexpr uint32_t delay = 4800, attack = 720, release = 1440;
    constexpr float target = .12589254f;
    hearlo::DelayLine line(48000, 1, delay, attack, release);
    line.setEnabled(true); line.reset(1, 1);
    std::vector<float> input(delay, 1), output(delay);
    line.process(input.data(), output.data(), delay);
    line.submit({1, 1, 0, 2544, target});
    line.process(input.data(), output.data(), 1200);
    float previous = output[1199];
    require(previous > target, "Late extension arrives after recovery is already audible");
    line.submit({1, 1, 1200, 3744, target});
    line.process(input.data(), output.data(), 3000);
    for (uint32_t i = 0; i < 3000; ++i) {
        require(std::abs(output[i] - previous) <= 1.5f * (1 - target) / attack + 1e-6f,
                "Late extension must not jump from recovery back to the floor");
        if (i >= 2544) require(output[i] == 1, "Late extension cannot grow past its accepted end");
        previous = output[i];
    }
    line.reset(2, 1);
    line.process(input.data(), output.data(), delay);
    line.submit({2, 1, 200, 2000, target});
    line.submit({2, 1, 2300, 4200, target});
    line.process(input.data(), output.data(), delay);
    for (uint32_t i = 2000; i <= 2300; ++i)
        require(output[i] == 1, "Same gain must not merge across an unconfirmed gap");
}

void touchingMuteEnvelopes() {
    constexpr uint32_t delay = 4800, edge = 144, join = 1440, end = 2400;
    auto render = [&](uint32_t quantum, bool single, uint32_t gap, uint32_t arrival) {
        hearlo::DelayLine line(48000, 1, delay, edge, edge);
        line.setEnabled(true); line.reset(1, 1);
        std::vector<float> input(delay, 1), scratch(delay), output(2880);
        line.process(input.data(), scratch.data(), delay);
        require(line.submit({1, 1, 480, single ? end : join, 0}), "Queue first mute interval");
        uint32_t cursor = 0;
        while (cursor < output.size()) {
            if (!single && cursor == arrival)
                require(line.submit({1, 1, join + gap, end, 0}), "Queue following mute interval");
            const auto next = cursor < arrival ? arrival : static_cast<uint32_t>(output.size());
            const auto count = std::min({quantum, next - cursor, static_cast<uint32_t>(output.size()) - cursor});
            line.process(input.data(), output.data() + cursor, count);
            cursor += count;
        }
        require(line.statistics().acceptedSpans == (single ? 1 : 2), "Touching mute retains decision accounting");
        return output;
    };
    const auto expected = render(240, true, 0, 960);
    for (const auto quantum : {240u, 127u, 1u}) {
        const auto actual = render(quantum, false, 0, 960);
        require(actual == expected, "Timely touching mute intervals must match one uninterrupted interval");
        const auto separate = render(quantum, false, 1, 960);
        require(separate[join] == 1, "Even a one-sample unconfirmed gap stays unchanged");
        const auto late = render(quantum, false, 0, join - edge / 2);
        require(late[join - edge / 2 - 1] > 0, "Late mute fixture has already begun recovering");
        for (uint32_t i = 1; i < late.size(); ++i)
            require(std::abs(late[i] - late[i-1]) <= 1.5f / edge + 1e-6f,
                    "Late touching mute cannot erase audible recovery with a hard gain jump");
    }
}

void queuePressure() {
    hearlo::SPSCQueue<uint64_t, 17> queue;
    constexpr uint64_t count = 200000;
    std::thread producer([&] { for (uint64_t i = 0; i < count; ++i) while (!queue.push(i)) std::this_thread::yield(); });
    for (uint64_t expected = 0; expected < count; ++expected) {
        uint64_t actual = count;
        while (!queue.pop(actual)) std::this_thread::yield();
        require(actual == expected, "SPSC retains ordering under concurrent pressure");
    }
    producer.join();
    hearlo::DelayLine line(48000, 1, 100);
    line.reset(1, 1);
    for (int i = 0; i < 128; ++i) require(line.submit({1, 1, 0, 1, 0.1f}), "Bounded queue capacity");
    require(!line.submit({1, 1, 0, 1, 0.1f}), "Full queue drops analysis instead of blocking playback");
    require(line.statistics().droppedSpans == 1, "Dropped analysis is observable");
}

void decibelFade() {
    constexpr uint32_t delay = 4800, attack = 720, release = 384, start = 600, end = 2520;
    constexpr float target = .12589254f;
    auto render = [&](uint32_t quantum, float floor, bool revoke, bool perDecision = false) {
        hearlo::DelayLine line(48000, 2, delay, attack, release,
                              perDecision ? hearlo::FadeCurve::amplitude : hearlo::FadeCurve::decibels);
        line.setEnabled(true); line.reset(1, 1);
        std::vector<float> input(delay * 2, 1), scratch(input.size()), output(input.size());
        line.process(input.data(), scratch.data(), delay);
        require(line.submit({1, 1, start, end, floor, release,
                             perDecision ? hearlo::FadeCurve::decibels : hearlo::FadeCurve::amplitude}), "Submit decibel envelope");
        for (uint32_t cursor = 0; cursor < delay;) {
            if (revoke && cursor == 1440) line.setConfigRevision(2);
            const auto stop = revoke && cursor < 1440 ? 1440u : delay;
            const auto count = std::min(quantum, stop - cursor);
            line.process(input.data(), output.data() + cursor * 2, count);
            cursor += count;
        }
        return output;
    };
    const auto output = render(960, target, false);
    require(output == render(960, target, false, true), "Product per-decision curve matches the audition replay exactly");
    require(output == render(127, target, false) && output == render(1, target, false),
            "Decibel fade is independent of callback partition");
    float maximumDbStep = 0;
    for (uint32_t i = 0; i < delay; ++i) {
        const float gain = output[i * 2];
        require(std::isfinite(gain) && gain >= target && gain <= 1 && gain == output[i * 2 + 1],
                "Decibel gain is finite, bounded, and shared by both channels");
        if (i <= start || i >= end - 1) require(gain == 1, "Decibel curve keeps boundaries and all outside samples dry");
        if (i) maximumDbStep = std::max(maximumDbStep,
            std::abs(20 * std::log10(gain / output[(i - 1) * 2])));
    }
    require(output[(start + attack) * 2] == target, "Decibel curve retains the selected floor");
    require(maximumDbStep <= 18.0f * 1.5f / release + 1e-5f, "Relative level slope stays within the analytic bound");
    const auto zero = render(127, 0, false);
    require(std::all_of(zero.begin(), zero.end(), [](float g) { return std::isfinite(g) && g >= 0 && g <= 1; }),
            "Exact mute does not evaluate log zero");
    const auto revoked = render(127, target, true);
    for (uint32_t i = 1441; i < delay; ++i)
        require(revoked[i * 2] >= revoked[(i - 1) * 2], "Revocation restores monotonically with decibel fading");
    for (uint32_t i = 1440 + release; i < delay; ++i)
        require(revoked[i * 2] == 1, "Decibel fading does not prolong revision recovery");
}
void shortMute() {
    constexpr uint32_t delay = 4800, edge = 144;
    auto render = [&](uint32_t quantum, bool perDecision) {
        hearlo::DelayLine line(48000,2,delay,perDecision ? 720 : edge,perDecision ? 1440 : edge);
        line.setEnabled(true); line.reset(1,1);
        std::vector<float> input(delay*2,1), scratch(delay*2), output(delay*2);
        line.process(input.data(),scratch.data(),delay);
        for (auto interval : {std::pair<uint64_t,uint64_t>{480,2400}, {2000,4200}})
            require(line.submit({1,1,interval.first,interval.second,0,perDecision ? edge : 0,
                                 hearlo::FadeCurve::amplitude,perDecision ? edge : 0}),"Submit short mute");
        for(uint32_t cursor=0;cursor<delay;) {
            const auto frames=std::min(quantum,delay-cursor);
            line.process(input.data(),output.data()+2*cursor,frames);cursor+=frames;
        }
        return output;
    };
    const auto output=render(960,true);
    require(output==render(960,false),"Per-span 3ms edges exactly match the reviewed global-edge replay");
    require(output==render(127,true)&&output==render(1,true),"Short mute is callback-partition independent");
    for(uint32_t i=0;i<delay;++i) {
        const float gain=output[2*i];
        require(gain>=0 && gain<=1 && gain==output[2*i+1],"Short mute is bounded and shared by channels");
        if(i<=480 || i>=4199)require(gain==1,"Short mute leaves boundaries and outside audio unchanged");
        if(i>=480+edge && i<4200-edge-1)require(gain==0,"Short mute reaches zero between its edges");
        if(i)require(std::abs(gain-output[2*i-2])<=1.5f/edge+1e-6f,"Short mute avoids a hard gain jump");
    }
}

void instantMute() {
    constexpr uint32_t delay=4800;
    auto render=[&](uint32_t quantum) {
        hearlo::DelayLine line(48000,2,delay,720,1440);
        line.setEnabled(true);line.reset(1,1);
        std::vector<float> input(delay*2),scratch(delay*2),output(delay*2);
        for(uint32_t i=0;i<delay;++i){input[i*2]=.1f+i*.0001f;input[i*2+1]=-input[i*2];}
        line.process(input.data(),scratch.data(),delay);
        for(const auto interval:{std::pair<uint64_t,uint64_t>{120,520},{480,880},{1000,1001}})
            require(line.submit({1,1,interval.first,interval.second,0,1,hearlo::FadeCurve::instant}),"Submit an exact silent interval");
        require(line.submit({1,2,1500,1700,0,1,hearlo::FadeCurve::instant}),"Queue a stale mute command");
        require(line.submit({1,1,2000,2200,.5f,1,hearlo::FadeCurve::instant}),"Queue an invalid nonzero instant command");
        for(uint32_t cursor=0;cursor<delay;){
            const auto count=std::min(quantum,delay-cursor);
            line.process(input.data(),output.data()+cursor*2,count);cursor+=count;
        }
        for(uint32_t i=0;i<delay;++i){
            const bool silent=(i>=120&&i<880)||i==1000;
            for(unsigned c=0;c<2;++c)
                require(output[i*2+c]==(silent?0:input[i*2+c]),
                        "Mute is exactly zero including edges and single-sample spans; outside PCM and timing remain unchanged");
        }
        require(line.statistics().acceptedSpans==3 && line.statistics().staleConfigSpans==1 && line.statistics().invalidSpans==1,
                "Mute retains normal command validation and stale-configuration rejection");
        return output;
    };
    const auto reference=render(960);
    require(reference==render(127)&&reference==render(1),"Instant mute is independent of callback partition");
}
}

int main() {
    passthrough();
    attenuationAndBoundaries();
    invalidAndLateResults();
    disablingAndRevision();
    revisionDuringAttenuation();
    revisionReleaseBoundaries();
    smoothWordEnvelope();
    longEnvelopeKeepsFastControlRelease();
    continuousWordEnvelope();
    perDecisionRelease();
    lateExtensionAndSeparateEnvelopes();
    touchingMuteEnvelopes();
    decibelFade();
    instantMute();
    shortMute();
    queuePressure();
    std::cout << "PASS: sample identity, fixed delay, envelopes, stale/late results, bypass, concurrent queue\n";
}
