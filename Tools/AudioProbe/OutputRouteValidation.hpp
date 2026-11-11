#pragma once

#include "hearlo/RateConverter.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace hearlo {
inline void validateOutputSampleRate(double rate) {
    if (!RateConverter::supportsDeviceRate(rate))
        throw std::runtime_error("Unsupported audio sample rate: " + std::to_string(rate));
}

// Control-thread check. The reader must include inactive aggregate members.
template <typename ReadSubDevices>
void validateOutputRoute(const std::string& outputUID, ReadSubDevices readSubDevices) {
    std::vector<std::string> pending{outputUID}, checked;
    while (!pending.empty()) {
        const auto uid = pending.back();
        pending.pop_back();
        if (uid.empty()) throw std::runtime_error("Output route contains an empty device UID");
        if (uid.rfind("com.gravtice.hearlo.", 0) == 0 || uid.rfind("com.hearlo.", 0) == 0)
            throw std::runtime_error("Refusing an output route containing a Hearlo virtual device: " + uid);
        if (std::find(checked.begin(), checked.end(), uid) != checked.end()) continue;
        checked.push_back(uid);
        const auto members = readSubDevices(uid);
        pending.insert(pending.end(), members.begin(), members.end());
    }
}
}
