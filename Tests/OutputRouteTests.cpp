#include "OutputRouteValidation.hpp"
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {
using Graph = std::map<std::string, std::vector<std::string>>;

void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}

void validate(const Graph& graph, const std::string& root) {
    hearlo::validateOutputRoute(root, [&](const std::string& uid) {
        const auto device = graph.find(uid);
        if (device == graph.end()) throw std::runtime_error("Device unavailable: " + uid);
        return device->second;
    });
}

void rejected(const Graph& graph, const std::string& root, const std::string& reason) {
    try { validate(graph, root); }
    catch (const std::runtime_error& error) {
        require(std::string(error.what()).find(reason) != std::string::npos, "Rejection identifies its cause");
        return;
    }
    require(false, "Unsafe or unverifiable route must be rejected");
}

void physicalOutputs() {
    for (const std::string uid : {"BuiltInSpeakerDevice", "USBHeadphones", "com.gravtice.hearlo-like.device", "com.hearlo-like.device"})
        validate({{uid, {}}}, uid);
}

void directHearloDevices() {
    for (const std::string uid : {"com.gravtice.hearlo.audio.speaker", "com.gravtice.hearlo.audio.monitor", "com.gravtice.hearlo.route",
                                  "com.hearlo.audio.speaker", "com.hearlo.audio.monitor", "com.hearlo.route"})
        rejected({}, uid, "Hearlo virtual device");
}

void aggregateWithInactiveHearlo() {
    // The old root-only prefix check accepted this UID. The inactive child has no device object.
    const std::string root = "user-multi-output";
    require(root.rfind("com.gravtice.hearlo.", 0) != 0, "Fixture exercises the old prefix-check gap");
    rejected({{root, {"BuiltInSpeakerDevice", "com.gravtice.hearlo.audio.speaker"}},
              {"BuiltInSpeakerDevice", {}}}, root, "Hearlo virtual device");
}

void nestedAggregate() {
    rejected({{"outer", {"inner"}}, {"inner", {"com.gravtice.hearlo.audio.monitor"}}},
             "outer", "Hearlo virtual device");
    rejected({{"outer", {"inner"}}, {"inner", {"com.hearlo.audio.monitor"}}},
             "outer", "Hearlo virtual device");
}

void safeAggregateAndSharedMembers() {
    const Graph graph{{"outer", {"left", "right"}}, {"left", {"speaker"}},
                      {"right", {"speaker", "headphones"}}, {"speaker", {}}, {"headphones", {}}};
    std::map<std::string, unsigned> reads;
    hearlo::validateOutputRoute("outer", [&](const std::string& uid) {
        require(++reads[uid] == 1, "Shared aggregate members are read once");
        return graph.at(uid);
    });
    require(reads.size() == graph.size(), "Every reachable output member is inspected");
}

void missingMember() {
    rejected({{"aggregate", {"disconnected"}}}, "aggregate", "Device unavailable: disconnected");
}

void missingUID() {
    rejected({}, "", "empty device UID");
    rejected({{"aggregate", {""}}}, "aggregate", "empty device UID");
}

void propertyReadFailure() {
    try {
        hearlo::validateOutputRoute("aggregate", [](const std::string&) -> std::vector<std::string> {
            throw std::runtime_error("Full member list is unreadable");
        });
    } catch (const std::runtime_error& error) {
        require(std::string(error.what()) == "Full member list is unreadable", "Read failure is not treated as a safe leaf");
        return;
    }
    require(false, "Incomplete topology must fail validation");
}

void membershipChange() {
    Graph graph{{"aggregate", {"speaker"}}, {"speaker", {}}};
    validate(graph, "aggregate");
    graph["aggregate"].push_back("com.gravtice.hearlo.audio.speaker");
    rejected(graph, "aggregate", "Hearlo virtual device");
}
}

int main() {
    for (const double rate : {8000.,16000.,24000.,32000.,44100.,48000.}) hearlo::validateOutputSampleRate(rate);
    for (const double rate : {0.,22050.,24000.5,96000.}) {
        try { hearlo::validateOutputSampleRate(rate); require(false, "Unsupported sample rate must fail"); }
        catch (const std::runtime_error& error) {
            require(std::string(error.what()) == "Unsupported audio sample rate: " + std::to_string(rate),
                    "Actual unsupported rate is available without a device identifier");
        }
    }
    physicalOutputs();
    directHearloDevices();
    aggregateWithInactiveHearlo();
    nestedAggregate();
    safeAggregateAndSharedMembers();
    missingMember();
    missingUID();
    propertyReadFailure();
    membershipChange();
    std::cout << "Output route validation: 9 cases passed\n";
}
