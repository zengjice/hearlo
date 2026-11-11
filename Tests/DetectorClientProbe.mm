#include "DetectorClient.hpp"
#include "../Shared/ProcessingStrength.hpp"
#include "DetectorRequestMetricsJSON.h"
#include "../Shared/ProcessResourcesJSON.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
hearlo::DetectorReply receive(hearlo::DetectorClient& client) {
    hearlo::DetectorReply reply;
    while (!client.takeReply(reply)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return reply;
}
}

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            if (argc != 6 && argc != 7 && argc != 8) throw std::invalid_argument("Usage: HearloDetectorProbe PCM SPANS REPORT THRESHOLD HOP_SAMPLES [gentle|strong] [light|qwen-metal]");
            const std::string strengthArg = argc >= 7 ? argv[6] : "strong";
            require(strengthArg == "gentle" || strengthArg == "strong", "Unknown processing strength");
            const auto strength = strengthArg == "gentle" ? hearlo::ProcessingStrength::gentle : hearlo::ProcessingStrength::strong;
            const std::string model = argc == 8 ? argv[7] : "light";
            require(model == "light" || model == "qwen-metal", "Unknown detector model");
            const float threshold = std::stof(argv[4]);
            const auto hop = static_cast<uint32_t>(std::stoul(argv[5]));
            require(hop == 160 || hop == 320, "Hop must be 160 or 320 samples");
            std::ifstream input(argv[1], std::ios::binary);
            std::ofstream spans(argv[2]);
            require(input.good() && spans.good(), "Cannot open probe input/output");
            spans.exceptions(std::ios::badbit | std::ios::failbit);
            spans << std::setprecision(9);
            const auto begin = Clock::now();
            const auto metrics = std::make_shared<hearlo::DetectorRequestMetrics>();
            const auto resources = std::make_shared<hearlo::ProcessResourceMailbox>();
            hearlo::DetectorClient client(threshold, hearlo::processingGain(strength), 1, metrics, resources, {}, model == "qwen-metal");
            while (!client.ready()) {
                hearlo::DetectorReply reply;
                if (client.takeReply(reply)) throw std::runtime_error(reply.error);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const double configureMs = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            std::array<float, 320> samples{};
            uint64_t nextSample = 0, decisions = 0;
            std::vector<double> workMs;
            while (input.read(reinterpret_cast<char*>(samples.data()), hop * sizeof(float)) || input.gcount()) {
                @autoreleasepool {
                    require(input.gcount() == static_cast<std::streamsize>(hop * sizeof(float)), "Truncated PCM packet");
                    const auto started = Clock::now();
                    require(client.submit(samples.data(), hop, 1, 1, nextSample), "Ready client rejected a request");
                    require(!client.submit(samples.data(), hop, 1, 1, nextSample), "Client accepted a second outstanding request");
                    auto reply = receive(client);
                    if (!reply.error.empty()) throw std::runtime_error(reply.error);
                    require(reply.streamEpoch == 1 && reply.generation == 1 && reply.configRevision == 1 &&
                            reply.firstSample == nextSample && reply.nextSample == nextSample + hop, "XPC timeline mismatch");
                    workMs.push_back(std::chrono::duration<double, std::milli>(Clock::now() - started).count());
                    for (uint32_t i = 0; i < reply.count; ++i) {
                        const auto& span = reply.spans[i];
                        spans << span.startSample << '\t' << span.endSample << '\t' << span.gain << '\n';
                        ++decisions;
                    }
                    nextSample = reply.nextSample;
                }
            }
            require(input.eof() && nextSample, "PCM input could not be read completely");
            spans.close();
            require(client.submit(samples.data(), hop, 1, 2, 0), "Client rejected a new generation");
            auto reset = receive(client);
            require(reset.error.empty() && reset.count == 0 && reset.generation == 2 && reset.nextSample == hop,
                    "New generation did not reset model and confirmation history");
            require(client.submit(samples.data(), hop, 1, 2, hop + 160), "Client rejected the discontinuity test");
            auto failure = receive(client);
            require(!failure.error.empty() && !client.ready(), "Discontinuity did not disable detection");
            require(!client.takeReply(failure), "One failure was delivered repeatedly");
            std::sort(workMs.begin(), workMs.end());
            NSDictionary* report = @{
                @"status":@"passed", @"samples":@(nextSample), @"packets":@(workMs.size()), @"spans":@(decisions),
                @"hop_samples":@(hop), @"configuration_ms":@(configureMs),
                @"processing_strength":@(hearlo::strengthName(strength)), @"target_gain":@(hearlo::processingGain(strength)),
                @"unpaced_request_wall_p95_ms":@(workMs[static_cast<size_t>((workMs.size() - 1) * .95)]),
                @"one_request_bound_verified":@YES, @"generation_reset_verified":@YES,
                @"discontinuity_disables_detector":@YES, @"system_audio_opened":@NO,
                @"request_timing":hearlo::detectorRequestMetricsJSON(metrics->snapshot()),
                @"detector_resources":hearlo::processResourcesJSON(resources->snapshot()),
                @"client_resources":hearlo::processResourcesJSON(),
                @"physical_latency_verified":@NO, @"model_quality_passed":@NO
            };
            NSError* error = nil;
            NSData* data = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:&error];
            NSString* reportPath = [NSString stringWithUTF8String:argv[3]];
            if (!data || ![data writeToFile:reportPath options:NSDataWritingWithoutOverwriting error:&error])
                throw std::runtime_error(error.localizedDescription.UTF8String ?: "Cannot write probe report");
            std::cout << "PASS: real model XPC replay, bounded requests, generation reset and discontinuity rejection\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
