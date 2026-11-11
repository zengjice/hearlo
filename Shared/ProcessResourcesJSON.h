#pragma once
#import <Foundation/Foundation.h>
#include "AsyncProcessResources.h"
#include <charconv>
#include <cstring>

namespace hearlo {

inline NSDictionary<NSString*, id>* processResourcesJSON(const ProcessResourceSnapshot& s) {
    return @{@"available":@(s.available), @"sample_count":@(s.samples), @"sample_errors":@(s.errors),
        @"observed_wall_us":@(s.observedWallUS), @"observed_cpu_us":@(s.observedCPUUS),
        @"interval_wall_us":@(s.intervalWallUS), @"interval_cpu_us":@(s.intervalCPUUS),
        @"resident_bytes":@(s.residentBytes), @"sampled_peak_resident_bytes":@(s.sampledPeakResidentBytes),
        @"sample_age_us":@(s.ageUS)};
}

inline NSDictionary<NSString*, id>* processResourcesJSON() {
    static AsyncProcessResourceSampler sampler;
    return processResourcesJSON(sampler.snapshot());
}

inline std::optional<ProcessResourceSnapshot> processResourcesFromJSON(NSDictionary* data) {
    if (![data isKindOfClass:NSDictionary.class]) return std::nullopt;
    NSNumber* available = data[@"available"];
    if (![available isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)available) != CFBooleanGetTypeID())
        return std::nullopt;
    ProcessResourceSnapshot value;
    value.available = available.boolValue;
    const std::pair<NSString*, uint64_t*> fields[]{
        {@"sample_count", &value.samples}, {@"sample_errors", &value.errors},
        {@"observed_wall_us", &value.observedWallUS}, {@"observed_cpu_us", &value.observedCPUUS},
        {@"interval_wall_us", &value.intervalWallUS}, {@"interval_cpu_us", &value.intervalCPUUS},
        {@"resident_bytes", &value.residentBytes}, {@"sampled_peak_resident_bytes", &value.sampledPeakResidentBytes},
        {@"sample_age_us", &value.ageUS}};
    for (const auto& field : fields) {
        NSNumber* number = data[field.first];
        if (![number isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)number) == CFBooleanGetTypeID())
            return std::nullopt;
        const char* start = number.stringValue.UTF8String;
        const char* end = start + std::strlen(start);
        const auto parsed = std::from_chars(start, end, *field.second);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return std::nullopt;
    }
    return value;
}

} // namespace hearlo
