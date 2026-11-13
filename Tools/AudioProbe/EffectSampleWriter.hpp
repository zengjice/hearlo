#pragma once
#import <Foundation/Foundation.h>
#include "hearlo/EffectSample.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <mach/mach_time.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <sys/statvfs.h>

namespace hearlo {
inline NSURL* effectSampleDirectory() {
    return [[NSFileManager.defaultManager URLsForDirectory:NSCachesDirectory inDomains:NSUserDomainMask].firstObject
        URLByAppendingPathComponent:@"com.gravtice.hearlo/EffectSample" isDirectory:YES];
}
inline void writeSampleJSON(NSURL* url, id value) {
    NSError* error = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&error];
    if (!data || ![data writeToURL:url options:NSDataWritingAtomic error:&error])
        throw std::runtime_error("Cannot save effect sample metadata");
}
inline NSString* sampleSHA(NSURL* url) {
    std::ifstream file(url.fileSystemRepresentation, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read effect sample payload");
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    CC_SHA256_CTX context; CC_SHA256_Init(&context);
    char bytes[16384];
    while (file.read(bytes,sizeof(bytes)) || file.gcount()) CC_SHA256_Update(&context,bytes,static_cast<CC_LONG>(file.gcount()));
    unsigned char digest[CC_SHA256_DIGEST_LENGTH]; CC_SHA256_Final(digest,&context);
#pragma clang diagnostic pop
    if (!file.eof()) throw std::runtime_error("Cannot hash effect sample payload");
    NSMutableString* result=[NSMutableString string];
    for (auto value:digest) [result appendFormat:@"%02x",value];
    return result;
}
inline void writeSampleAudio(NSURL* url, const float* values, uint64_t frames, uint32_t rate, uint16_t channels, bool wave=true) {
    std::ofstream file(url.fileSystemRepresentation,std::ios::binary | std::ios::trunc);
    const uint32_t size=static_cast<uint32_t>(frames*channels*sizeof(float));
    auto u16=[&](uint16_t x){file.put(x&255);file.put(x>>8);};
    auto u32=[&](uint32_t x){u16(x&65535);u16(x>>16);};
    if (wave) {
        file.write("RIFF",4);u32(size+36);file.write("WAVEfmt ",8);u32(16);u16(3);u16(channels);
        u32(rate);u32(rate*channels*4);u16(channels*4);u16(32);file.write("data",4);u32(size);
    }
    file.write(reinterpret_cast<const char*>(values),size);file.close();
    if (!file) throw std::runtime_error("Cannot save effect sample audio (check free disk space)");
}

inline void saveEffectSample(const EffectSampleData& data, NSURL* folder, NSDictionary* metadata) {
    writeSampleAudio([folder URLByAppendingPathComponent:@"original.wav"],data.original.data(),data.audioFrames,48000,2);
    writeSampleAudio([folder URLByAppendingPathComponent:@"processed.wav"],data.processed.data(),data.audioFrames,48000,2);
    writeSampleAudio([folder URLByAppendingPathComponent:@"gain.f32"],data.gains.data(),data.audioFrames,48000,1,false);
    writeSampleAudio([folder URLByAppendingPathComponent:@"device-output.wav"],data.deviceOutput.data(),data.deviceFrames,data.deviceRate,data.channels);
    NSMutableArray* audio=[NSMutableArray array],*device=[NSMutableArray array],*decisions=[NSMutableArray array],*model=[NSMutableArray array];
    for (size_t i=0;i<data.audioBlockCount;++i) {
        const auto& b=data.audioBlocks[i];
        [audio addObject:@{@"file_frame":@(b.offset),@"source_start":@(b.sourceStart),@"frames":@(b.frames),
            @"input_callback_host_time":@(b.callbackHostTime),@"gain_recorded_host_time":@(b.gainHostTime),
            @"revision":@(b.revision),@"processing_enabled":@(b.enabled)}];
    }
    for (size_t i=0;i<data.deviceBlockCount;++i) {
        const auto& b=data.deviceBlocks[i];
        [device addObject:@{@"file_frame":@(b.offset),@"device_start":@(b.deviceStart),@"frames":@(b.frames),@"callback_host_time":@(b.callbackHostTime)}];
    }
    const char* statuses[]={"accepted","expired","invalid","stale_stream","stale_config"};
    for (size_t i=0;i<data.decisionCount;++i) {
        const auto& e=data.decisions[i];
        [decisions addObject:@{@"epoch":@(e.epoch),@"revision":@(e.revision),@"source_start":@(e.start),@"source_end":@(e.end),
            @"captured_cursor":@(e.captured),@"played_cursor":@(e.played),@"requested_gain":std::isfinite(e.gain)?@(e.gain):NSNull.null,
            @"status":@(statuses[static_cast<unsigned>(e.status)]),@"release_frames48":@(e.releaseFrames),@"attack_frames48":@(e.attackFrames),
            @"gain_curve":e.instantMute ? @"instant" : e.decibelFade ? @"decibels" : @"amplitude"}];
    }
    const char* states[]={"disabled","configuring","ready","failed","warming","idle"};
    const char* kinds[]={"request","reply","candidate"};
    for (size_t i=0;i<data.modelEventCount;++i) {
        const auto& e=data.modelEvents[i];
        [model addObject:@{@"kind":@(kinds[e.kind]),@"state":@(states[e.state]),@"epoch":@(e.epoch),@"revision":@(e.revision),
            @"observed_host_time":@(e.hostTime),
            @"generation":@(e.generation),@"analysis_start":@(e.first),@"analysis_end":@(e.next),@"mapped":@(e.mapped),
            @"source_start":@(e.sourceStart),@"source_end":@(e.sourceEnd),@"request_id":@(e.requestID),@"round_trip_us":@(e.roundTripUS),
            @"service_us":@(e.serviceUS),@"consumer_wait_us":@(e.consumerUS),@"candidate_count":@(e.spans),@"error":@(e.error)}];
    }
    NSMutableArray* applied=[NSMutableArray array];
    uint64_t begin=0,deep=0,signal=0,attenuated=0,clipped=0;bool inside=false;
    float minimum=1;double beforeEnergy=0,afterEnergy=0;
    for(uint64_t i=0;i<=data.audioFrames;++i) {
        const float gain=i<data.audioFrames?data.gains[i]:1;
        if(gain<.999f) {if(!inside){inside=true;begin=i;minimum=1;}minimum=std::min(minimum,gain);}
        else if(inside) {[applied addObject:@{@"file_start":@(begin),@"file_end":@(i),@"minimum_gain":@(minimum)}];inside=false;}
        if(i==data.audioFrames)break;
        bool nonzero=false,clip=false;
        for(size_t c=0;c<2;++c){const auto a=data.original[i*2+c],b=data.processed[i*2+c];
            nonzero|=a!=0;clip|=std::abs(a)>1;beforeEnergy+=double(a)*a;afterEnergy+=double(b)*b;}
        if(nonzero){++signal;if(gain<.999f)++attenuated;if(gain<=.5011872f)++deep;}
        if(clip)++clipped;
    }
    writeSampleJSON([folder URLByAppendingPathComponent:@"timeline.json"],@{@"audio_blocks":audio,@"device_blocks":device,
        @"playback_decisions":decisions,@"model_events":model,@"actual_gain_intervals":applied});
    NSMutableDictionary* manifest=[metadata mutableCopy];
    NSMutableDictionary* models=[NSMutableDictionary dictionary];
    NSURL* resources=[NSBundle.mainBundle.bundleURL URLByAppendingPathComponent:@"Contents/XPCServices/HearloDetector.xpc/Contents/Resources"];
    for (NSString* name in @[@"model.json",@"qwen-model.json"]) {
        NSData* bytes=[NSData dataWithContentsOfURL:[resources URLByAppendingPathComponent:name]];
        id source=bytes ? [NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil] : nil;
        if (![source isKindOfClass:NSDictionary.class]) continue;
        NSMutableDictionary* identity=[NSMutableDictionary dictionary];
        for (NSString* key in @[@"kind",@"model",@"threshold",@"onnx_sha256",@"files",@"backend",@"confirmation_frames"])
            if (source[key]) identity[key]=source[key];
        models[name]=identity;
    }
    manifest[@"model_identity"]=models;
    manifest[@"status"]=@"complete";manifest[@"audio_frames"]=@(data.audioFrames);manifest[@"device_frames"]=@(data.deviceFrames);
    manifest[@"overflow"]=@(data.overflow.load());manifest[@"duration_seconds"]=@(data.audioFrames/48000.0);
    bool contiguous=true;
    for(size_t i=1;i<data.audioBlockCount;++i)
        contiguous &= data.audioBlocks[i].sourceStart==data.audioBlocks[i-1].sourceStart+data.audioBlocks[i-1].frames;
    manifest[@"source_contiguous"]=@(contiguous);
    manifest[@"sample_summary"]=@{@"nonzero_source_frames":@(signal),@"attenuated_nonzero_frames":@(attenuated),
        @"at_least_6db_nonzero_frames":@(deep),@"source_above_full_scale_frames":@(clipped),
        @"overall_energy_change_db":beforeEnergy>0&&afterEnergy>0?@(10*std::log10(afterEnergy/beforeEnergy)):NSNull.null};
    manifest[@"audio_scope"]=@"original/processed: source-aligned 48kHz stereo immediately before/after actual gain, before device resampling; original includes input resampling";
    manifest[@"device_output_scope"]=@"software samples delivered to output callback after device conversion/channel mix; NOT acoustic loopback, independently timed";
    manifest[@"coordinates"]=@"half-open sample intervals; source=48kHz within stream_epoch; analysis=16kHz within generation; file offsets from timeline.json";
    manifest[@"gain_format"]=@"gain.f32: little-endian Float32, one actual linear gain per original/processed frame; dB=20*log10(gain)";
    manifest[@"model_scores"]=@"not available in current detector RPC; zero-candidate replies are retained, not treated as verified non-fillers";
    manifest[@"model_state_captured"]=@NO;
    manifest[@"replay_limit"]=@"bounded excerpt only; model state and audio before capture are not serialized, so a cold replay need not reproduce a long-running model";
    manifest[@"microphone_recorded"]=@NO;manifest[@"physical_latency_measured"]=@NO;
    NSMutableDictionary* hashes=[NSMutableDictionary dictionary];
    for (NSString* name in @[@"original.wav",@"processed.wav",@"gain.f32",@"device-output.wav",@"timeline.json"])
        hashes[name]=sampleSHA([folder URLByAppendingPathComponent:name]);
    manifest[@"sha256"]=hashes;
    writeSampleJSON([folder URLByAppendingPathComponent:@"manifest.json"],manifest);
}

// One active buffer and at most one pending buffer; disk work never runs on audio threads.
class EffectSampleSession {
public:
    static constexpr uint64_t minimumFreeBytes = 512*1024*1024;
    static constexpr unsigned segmentSeconds = 18, postRollSeconds = 10;
    using SpaceCheck = bool (*)(NSURL*, uint64_t);
    explicit EffectSampleSession(EffectSample& trace, NSURL* folder=effectSampleDirectory(), SpaceCheck spaceCheck=hasSpace)
        : trace_(trace),folder_(folder),spaceCheck_(spaceCheck) {}
    ~EffectSampleSession() { finish(@"route_ended"); wait(); }
    void start(uint32_t rate,uint32_t channels,NSDictionary* metadata) {
        poll();
        if (trace_.active() || preparing_.valid() || writing_.valid() || pending_) return;
        id_=[NSUUID.UUID.UUIDString copy];state_=@"preparing";error_=nil;frames_=0;sequence_=0;bytes_=0;retainedFrames_=0;
        segments_=[NSMutableArray array];markers_=[NSMutableArray array];controls_=[NSMutableArray array];
        try {
            metadata_=[metadata mutableCopy];metadata_[@"schema"]=@"hearlo-effect-sample-v1";metadata_[@"session_id"]=id_;
            metadata_[@"device_rate"]=@(rate);metadata_[@"device_channels"]=@(channels);
            metadata_[@"created_at"]=[[NSISO8601DateFormatter new] stringFromDate:NSDate.date];
            mach_timebase_info_data_t timebase{};mach_timebase_info(&timebase);
            metadata_[@"host_clock"]=@{@"kind":@"mach_absolute_time",@"numer":@(timebase.numer),@"denom":@(timebase.denom)};
            latestControl_=nil;rate_=rate;channels_=channels;
            NSURL* folder=folder_;auto spaceCheck=spaceCheck_;NSDictionary* initialIndex=indexValue();
            // Replacing a long recording and allocating buffers must not block callback progress reports.
            preparing_=std::async(std::launch::async,[folder,spaceCheck,rate,channels,initialIndex]() -> PrepareResult {
                @autoreleasepool {try {
                    NSFileManager* fm=NSFileManager.defaultManager;
                    NSURL* parent=[folder URLByDeletingLastPathComponent];
                    if (![fm createDirectoryAtURL:parent withIntermediateDirectories:YES attributes:@{NSFilePosixPermissions:@0700} error:nil])
                        throw std::runtime_error("Cannot create diagnostic cache");
                    if (!spaceCheck(parent,768*1024*1024))
                        throw std::runtime_error("诊断录音需至少768MiB剩余空间；长录音导出还需额外空间。");
                    auto data=std::make_unique<EffectSampleData>(rate,channels);
                    if ([fm fileExistsAtPath:folder.path] && ![fm removeItemAtURL:folder error:nil])
                        throw std::runtime_error("Cannot replace previous diagnostic recording");
                    if (![fm createDirectoryAtURL:folder withIntermediateDirectories:NO attributes:@{NSFilePosixPermissions:@0700} error:nil])
                        throw std::runtime_error("Cannot create diagnostic folder");
                    writeSampleJSON([folder URLByAppendingPathComponent:@"session.json"],initialIndex);
                    return {std::move(data),{}};
                } catch(const std::exception& error){return {{},error.what()};}}
            });
        } catch (const std::exception& error) { fail(error.what()); }
    }
    void mark(uint64_t sourceFrame) {
        if (!trace_.active() || markers_.count) return;
        [markers_ addObject:@{@"source_cursor":@(sourceFrame),@"host_time":@(mach_absolute_time()),
            @"recorded_at":[[NSISO8601DateFormatter new] stringFromDate:NSDate.date],
            @"meaning":@"User noticed a preceding problem; not an exact annotation boundary"}];
        marked_=Clock::now();state_=@"ending";
        try {index();} catch(const std::exception& error){fail(error.what());finish(@"metadata_write_failed");}
    }
    void finish(NSString* reason,NSDictionary* ending=nil) {
        if (preparing_.valid()) {state_=@"saving";return;}
        if (!trace_.active()) return;
        auto data=trace_.stop();frames_=data->audioFrames;state_=@"saving";
        pendingMetadata_=segmentMetadata(*data,reason,ending);pending_=std::move(data);
        try {if(!writing_.valid()) launchPending();index();}
        catch(const std::exception& error){pending_.reset();fail(error.what());}
    }
    void control(uint64_t value,uint64_t sourceFrame) {
        if (preparing_.valid()) {metadata_[@"initial_control"]=@(value);latestControl_=@(value);return;}
        if (!trace_.active()) return;
        if (controls_.count<128) [controls_ addObject:@{@"value":@(value),@"source_frame":@(sourceFrame),@"host_time":@(mach_absolute_time())}];
        latestControl_=@(value);
    }
    void poll(NSDictionary* ending=nil) {
        try {
            if (preparing_.valid()) {
                if (preparing_.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
                auto prepared=preparing_.get();
                if (!prepared.error.empty()) {fail(prepared.error.c_str());return;}
                if (![state_ isEqual:@"preparing"]) {state_=@"ready";index();return;}
                segmentStarted_=Clock::now();trace_.start(std::move(prepared.data));state_=@"capturing";
            }
            if(writing_.valid() && writing_.wait_for(std::chrono::seconds(0))==std::future_status::ready) {
                auto result=writing_.get();
                if(!result.error.empty()) {
                    [NSFileManager.defaultManager removeItemAtURL:writingFolder_ error:nil];
                    fail(result.error.c_str());
                    // A failed disk is not retried; preserve earlier complete segments only.
                    trace_.stop();pending_.reset();
                } else {
                    writingSummary_[@"bytes"]=@(result.bytes);[segments_ addObject:writingSummary_];bytes_+=result.bytes;
                    retainedFrames_ += [writingSummary_[@"audio_frames"] unsignedLongLongValue];
                    if(pending_) launchPending();
                    else if(!trace_.active()) state_=error_ ? @"failed" : @"ready";
                }
                index();
            }
            if(!trace_.active()) return;
            if(markers_.count && Clock::now()-marked_>=std::chrono::seconds(postRollSeconds)) {
                finish(@"marked_problem_post_roll",ending);return;
            }
            if(trace_.full()) {fail("诊断缓存来不及切段，已停止录音；声音接入不受影响。");finish(@"capacity_limit",ending);return;}
            if(trace_.frames()<segmentSeconds*48000 && Clock::now()-segmentStarted_<std::chrono::seconds(segmentSeconds)) return;
            if(writing_.valid()) {fail("诊断写盘较慢，已停止录音并保留已采集片段。");finish(@"writer_backpressure",ending);return;}
            if(!spaceCheck_(folder_,minimumFreeBytes)) {fail("磁盘空间不足，已停止诊断录音；已录片段保留，可导出。");finish(@"low_disk_space",ending);return;}
            auto next=std::make_unique<EffectSampleData>(rate_,channels_);
            auto data=trace_.rotate(std::move(next));
            pendingMetadata_=segmentMetadata(*data,@"segment_rotation",ending);pending_=std::move(data);
            segmentStarted_=Clock::now();metadata_[@"beginning"]=ending ?: @{};controls_=[NSMutableArray array];
            if(latestControl_)metadata_[@"initial_control"]=latestControl_;
            launchPending();index();
        } catch(const std::exception& error) {
            fail(error.what());pending_.reset();finish(@"diagnostic_error",ending);
        }
    }
    void wait() {
        while(preparing_.valid() || writing_.valid() || pending_) {
            if(preparing_.valid())preparing_.wait();
            if(writing_.valid())writing_.wait();
            poll();
        }
    }
    bool present() const { return id_ != nil; }
    bool active() const { return trace_.active(); }
    NSDictionary* snapshot() const {
        return @{@"state":state_ ?: @"idle",@"session_id":id_ ?: @"",@"frames":@(trace_.active()?trace_.frames():frames_),
            @"mode":@"continuous",@"segment_seconds":@(segmentSeconds),@"retained_segments":@(segments_.count),
            @"retained_bytes":@(bytes_),@"retained_frames":@(retainedFrames_),
            @"minimum_free_bytes":@(minimumFreeBytes),@"evicted_segments":@0,
            @"marker_count":@(markers_.count),@"error":error_ ?: NSNull.null};
    }
private:
    using Clock=std::chrono::steady_clock;
    struct PrepareResult { std::unique_ptr<EffectSampleData> data;std::string error; };
    struct WriteResult { std::string error;uint64_t bytes=0; };
    static bool hasSpace(NSURL* url,uint64_t required) {
        struct statvfs disk{};
        return !statvfs(url.fileSystemRepresentation,&disk) && uint64_t(disk.f_bavail)*disk.f_frsize>=required;
    }
    void fail(const char* message) {error_=@(message);state_=@"failed";}
    NSMutableDictionary* segmentMetadata(const EffectSampleData& data,NSString* reason,NSDictionary* ending) {
        NSMutableDictionary* m=[metadata_ mutableCopy];
        m[@"segment_index"]=@(++sequence_);m[@"stop_reason"]=reason;m[@"ending"]=ending ?: @{};m[@"controls"]=[controls_ copy];
        m[@"source_start"]=data.audioBlockCount ? @(data.audioBlocks[0].sourceStart) : NSNull.null;
        const auto& last=data.audioBlocks[data.audioBlockCount ? data.audioBlockCount-1 : 0];
        m[@"source_end"]=data.audioBlockCount ? @(last.sourceStart+last.frames) : NSNull.null;
        m[@"audio_frames"]=@(data.audioFrames);return m;
    }
    void launchPending() {
        NSString* name=[NSString stringWithFormat:@"segment-%06llu",[pendingMetadata_[@"segment_index"] unsignedLongLongValue]];
        writingFolder_=[folder_ URLByAppendingPathComponent:name isDirectory:YES];
        if(![NSFileManager.defaultManager createDirectoryAtURL:writingFolder_ withIntermediateDirectories:NO attributes:@{NSFilePosixPermissions:@0700} error:nil])
            throw std::runtime_error("Cannot create diagnostic segment");
        writingSummary_=[@{@"directory":name,@"source_start":pendingMetadata_[@"source_start"],@"source_end":pendingMetadata_[@"source_end"],
            @"audio_frames":pendingMetadata_[@"audio_frames"],@"stop_reason":pendingMetadata_[@"stop_reason"]} mutableCopy];
        NSDictionary* metadata=[pendingMetadata_ copy];NSURL* folder=writingFolder_;
        writing_=std::async(std::launch::async,[data=std::move(pending_),metadata,folder]() -> WriteResult {
            @autoreleasepool {try {
                saveEffectSample(*data,folder,metadata);uint64_t bytes=0;
                for(NSURL* file in [NSFileManager.defaultManager contentsOfDirectoryAtURL:folder includingPropertiesForKeys:nil options:0 error:nil])
                    bytes += [[NSFileManager.defaultManager attributesOfItemAtPath:file.path error:nil] fileSize];
                return {{},bytes};
            } catch(const std::exception& error){return {error.what(),0};}}
        });
    }
    NSDictionary* indexValue() const {
        NSMutableDictionary* value=[snapshot() mutableCopy];value[@"schema"]=@"hearlo-effect-session-v2";
        value[@"segments"]=segments_ ?: @[];value[@"markers"]=markers_ ?: @[];value[@"post_roll_seconds"]=@(postRollSeconds);
        value[@"created_at"]=metadata_[@"created_at"] ?: @"";
        value[@"retention"]=@"All completed segments retained for this recording; low disk space stops capture without evicting earlier segments. Explicitly starting a new recording replaces the previous unexported cache.";
        value[@"microphone_recorded"]=@NO;
        return value;
    }
    void index() {writeSampleJSON([folder_ URLByAppendingPathComponent:@"session.json"],indexValue());}
    EffectSample& trace_;NSURL* folder_;NSURL* writingFolder_=nil;
    NSString* id_=nil,*state_=nil,*error_=nil;
    NSMutableDictionary* metadata_=nil,*pendingMetadata_=nil,*writingSummary_=nil;
    NSMutableArray* controls_=nil,*segments_=nil,*markers_=nil;
    Clock::time_point segmentStarted_,marked_;
    uint64_t frames_=0,sequence_=0,bytes_=0,retainedFrames_=0;
    SpaceCheck spaceCheck_;
    uint32_t rate_=0,channels_=0;NSNumber* latestControl_=nil;
    std::unique_ptr<EffectSampleData> pending_;
    std::future<PrepareResult> preparing_;
    std::future<WriteResult> writing_;
};
}
