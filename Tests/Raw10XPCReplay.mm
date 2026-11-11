#include "DetectorClient.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
hearlo::DetectorReply receive(hearlo::DetectorClient& client) {
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    hearlo::DetectorReply result;
    while (!client.takeReply(result)) {
        require(Clock::now() < deadline, "Missing bounded XPC reply");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return result;
}
uint64_t callbackSample(double ready) {
    uint64_t tick = static_cast<uint64_t>(std::ceil(ready*200));
    while (double(tick)/200 < ready) ++tick;
    while (tick && double(tick-1)/200 >= ready) --tick;
    return tick*80;
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            require(argc == 5, "Expected audio.f32 report.json logical|paced hop160|320");
            const std::string mode = argv[3]; const uint32_t hop = std::stoul(argv[4]);
            require((mode == "logical" || mode == "paced") && (hop == 160 || hop == 320), "Invalid mode or packet size");
            require(!std::filesystem::exists(argv[2]), "Output report already exists");
            std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
            require(bool(input) && input.tellg() > 0 && uint64_t(input.tellg()) % (160*sizeof(float)) == 0,
                    "Expected whole10ms Float32 PCM, without synthetic EOF padding");
            std::vector<float> audio(static_cast<size_t>(input.tellg())/sizeof(float));
            input.seekg(0); input.read(reinterpret_cast<char*>(audio.data()),static_cast<std::streamsize>(audio.size()*sizeof(float)));
            require(bool(input), "PCM read failed");
            auto metrics = std::make_shared<hearlo::DetectorRequestMetrics>();
            hearlo::DetectorClient client(.995f,.12589254f,1,metrics);
            const auto configureEnd = Clock::now()+std::chrono::seconds(11);
            while (!client.ready()) {
                hearlo::DetectorReply error;
                require(!client.takeReply(error), error.error.empty() ? "Configuration failed" : error.error.c_str());
                require(Clock::now()<configureEnd, "Configuration deadline exceeded");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            NSMutableArray* packets = [NSMutableArray array];
            uint64_t spanCount = 0;
            const auto origin = Clock::now();
            for (uint64_t offset = 0; offset < audio.size(); offset += hop) {
                @autoreleasepool {
                    const auto count = static_cast<uint32_t>(std::min<uint64_t>(hop,audio.size()-offset));
                    require(count==160 || count==320, "Partial EOF packet is outside the existing RPC contract");
                    const uint64_t captured = offset+count;
                    if (mode=="paced") std::this_thread::sleep_until(origin+std::chrono::duration<double>(double(captured)/16000));
                    const auto begin = Clock::now();
                    require(client.submit(audio.data()+offset,count,1,1,offset), "Ready XPC client rejected PCM");
                    const auto reply = receive(client);
                    require(reply.error.empty(), reply.error.c_str());
                    require(reply.streamEpoch==1 && reply.generation==1 && reply.configRevision==1 &&
                            reply.firstSample==offset && reply.nextSample==captured, "XPC capture timeline changed");
                    const double available = mode=="logical" ? double(captured)/16000+.005 : std::chrono::duration<double>(Clock::now()-origin).count();
                    const auto callback = callbackSample(available);
                    NSMutableArray* spans = [NSMutableArray array];
                    for (uint32_t i = 0; i < reply.count; ++i) {
                        const auto& span = reply.spans[i];
                        require(span.startSample<span.endSample && span.endSample<=captured, "Invalid source span");
                        const auto first = std::max(span.startSample,callback>1600 ? callback-1600 : 0);
                        [spans addObject:@{@"raw_start":@(span.startSample),@"start":@(first),@"end":@(span.endSample),
                            @"gain":@(span.gain),@"expired":@(first>=span.endSample)}];
                        ++spanCount;
                    }
                    const double returned = mode=="logical" ? available : std::chrono::duration<double>(Clock::now()-origin).count();
                    [packets addObject:@{@"first":@(offset),@"captured":@(captured),@"available_at":@(available),
                        @"returned_at":@(returned),@"callback":@(callback),@"spans":spans,
                        @"round_trip_ms":@(std::chrono::duration<double,std::milli>(Clock::now()-begin).count()),
                        @"service_wall_us":@(metrics->snapshot().lastReply.processingWallUS)}];
                }
            }
            NSDictionary* result = @{@"mode":@(mode.c_str()),@"hop":@(hop),@"samples":@(audio.size()),@"packets":packets,
                @"raw_spans":@(spanCount),@"hardware_audio_used":@NO};
            NSError* error = nil;
            NSData* encoded = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:&error];
            require(encoded && !error, "Unable to encode replay report");
            require([encoded writeToFile:@(argv[2]) options:NSDataWritingWithoutOverwriting error:&error], "Unable to write replay report");
            std::cout << "PASS packets=" << packets.count << " raw_spans=" << spanCount << '\n';
        } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
    }
}
