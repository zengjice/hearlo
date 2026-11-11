#pragma once
#import <Foundation/Foundation.h>
#include "DetectorRequestMetrics.hpp"

namespace hearlo {
inline NSDictionary* detectorReplyTimingJSON(const DetectorRequestMetrics::ReplyTiming& value) {
    const char* states[] = {"none", "pending", "consumed", "discarded"};
    return @{@"request_id":@(value.requestID), @"round_trip_us":@(value.roundTripUS),
        @"processing_wall_us":@(value.processingWallUS), @"processing_cpu_us":@(value.processingCPUUS),
        @"outside_processing_us":@(value.outsideProcessingUS), @"consumer_wait_us":@(value.consumerWaitUS),
        @"service_timing_valid":@(value.serviceTimingValid), @"reply_state":@(states[static_cast<unsigned>(value.state)])};
}
inline NSDictionary* detectorRequestMetricsJSON(const DetectorRequestMetrics::Snapshot& value) {
    NSMutableArray* bounds = [NSMutableArray array];
    NSMutableArray* buckets = [NSMutableArray array];
    for (auto bound : DetectorRequestMetrics::upperBoundsUS) [bounds addObject:@(bound)];
    for (auto count : value.successBuckets) [buckets addObject:@(count)];
    NSMutableDictionary* result = [@{@"model":@(value.model.c_str()), @"backend":@(value.backend.c_str()), @"scope":@"submit_to_validated_reply", @"submitted":@(value.submitted), @"succeeded":@(value.succeeded),
        @"failed":@(value.failed), @"timed_out":@(value.timedOut), @"cancelled":@(value.cancelled), @"pending":@(value.pending),
        @"success_upper_bounds_us":bounds, @"success_buckets":buckets,
        @"success_total_us":@(value.successTotalUS), @"success_maximum_us":@(value.successMaximumUS),
        @"breakdown":@{@"scope":@"process_call_and_client_mailbox", @"timed_replies":@(value.timedReplies),
            @"invalid_service_timings":@(value.invalidServiceTimings), @"consumed_replies":@(value.consumedReplies),
            @"discarded_replies":@(value.discardedReplies), @"pending_replies":@(value.pendingReplies),
            @"last":detectorReplyTimingJSON(value.lastReply), @"slowest_reply":detectorReplyTimingJSON(value.slowestReply),
            @"slowest_consumer":detectorReplyTimingJSON(value.slowestConsumer)}} mutableCopy];
    const auto& configuration = value.configuration;
    NSMutableArray* configurationBuckets = [NSMutableArray array];
    for (auto count : configuration.successBuckets) [configurationBuckets addObject:@(count)];
    result[@"configuration"] = @{@"scope":@"current_configuration_only", @"revision":@(configuration.revision),
        @"submitted":@(configuration.submitted), @"succeeded":@(configuration.succeeded), @"failed":@(configuration.failed),
        @"timed_out":@(configuration.timedOut), @"cancelled":@(configuration.cancelled),
        @"success_total_us":@(configuration.successTotalUS), @"success_maximum_us":@(configuration.successMaximumUS),
        @"success_buckets":configurationBuckets, @"success_upper_bounds_us":bounds};
    const auto& failure = value.lastFailure;
    if (failure.requestID) {
        const char* origins[] = {"none", "poll", "reply", "request", "connection"};
        NSMutableDictionary* fields = [@{@"request_id":@(failure.requestID), @"elapsed_us":@(failure.elapsedUS),
            @"outcome":failure.outcome == DetectorRequestMetrics::Outcome::timedOut ? @"timed_out" : @"failed",
            @"origin":@(origins[static_cast<unsigned>(failure.origin)]),
            @"callback_observed":@(failure.callback.observed)} mutableCopy];
        if (failure.callback.observed) {
            fields[@"callback_arrival_us"] = @(failure.callback.arrivalUS);
            fields[@"callback_mailbox_wait_us"] = @(failure.callback.mailboxWaitUS);
            fields[@"processing_wall_us"] = @(failure.callback.processingWallUS);
            fields[@"processing_cpu_us"] = @(failure.callback.processingCPUUS);
            fields[@"service_timing_valid"] = @(failure.callback.serviceTimingValid);
        }
        result[@"last_failure"] = fields;
    }
    return result;
}
}
