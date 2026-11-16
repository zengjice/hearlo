#include "DetectorPipeline.hpp"
#include "../Tools/AudioProbe/PlaybackWorker.hpp"
#include "../Shared/ProcessingStrength.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <mach/mach_time.h>

namespace {
using Clock=std::chrono::steady_clock;
void require(bool value,const char* message){if(!value)throw std::runtime_error(message);}
}

int main(int argc,char** argv){
    @autoreleasepool {
        try {
            require(argc>=4&&argc<=8,"Expected stereo48.f32 gain48.f32 report.json [gentle|strong|mute] [light|qwen-metal] [--trace [240|960]]");
            const bool trace=argc>=7;
            require(!trace || std::string(argv[6])=="--trace","Expected --trace");
            require(argc<8 || std::string(argv[7])=="240" || std::string(argv[7])=="960","Expected 240 or 960 callback frames");
            const uint32_t quantum=argc==8&&std::string(argv[7])=="960"?960:240;
            const std::string strength=argc>=5?argv[4]:"strong";
            require(strength=="gentle"||strength=="strong"||strength=="mute","Expected gentle, strong or mute processing");
            const bool switchModels=argc>=6 && std::string(argv[5])=="qwen-switch";
            const bool qwen=argc>=6 && (std::string(argv[5])=="qwen-metal" || switchModels);
            require(argc<6 || qwen || std::string(argv[5])=="light","Unknown model selection");
            const float targetGain=hearlo::processingGain(strength=="mute"?hearlo::ProcessingStrength::mute:strength=="gentle"?hearlo::ProcessingStrength::gentle:hearlo::ProcessingStrength::strong);
            require(!std::filesystem::exists(argv[2])&&!std::filesystem::exists(argv[3]),"Output already exists");
            std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
            require(bool(file)&&file.tellg()>0&&uint64_t(file.tellg())%(quantum*2*sizeof(float))==0,"Expected whole callback blocks of 48k stereo PCM");
            std::vector<float> input(static_cast<size_t>(file.tellg())/sizeof(float));
            file.seekg(0);file.read(reinterpret_cast<char*>(input.data()),static_cast<std::streamsize>(input.size()*sizeof(float)));
            require(bool(file),"Input read failed");
            const uint64_t frames=input.size()/2;
            constexpr uint32_t delay=4800;
            const uint32_t totalDelay=delay+quantum;
            hearlo::AnalysisFeed analysis(1);
            auto playback=std::make_unique<hearlo::PlaybackFeed>(48000,quantum,delay,&analysis,1);
            // Keep only bounded event telemetry; full source audio is already in input.
            if(trace)playback->effectSample.start(std::make_unique<hearlo::EffectSampleData>(48000,2,1));
            hearlo::PlaybackWorker worker(*playback,48000,quantum,0,true);
            hearlo::DetectorStatistics stats;
#if defined(HEARLO_MFA_LINEAR_MODEL)
            constexpr float threshold=.9872376885394987f;
#else
            constexpr float threshold=.995f;
#endif
            auto pipeline=std::make_unique<hearlo::DetectorPipeline>(analysis,*playback,stats,threshold,1,targetGain,std::shared_ptr<hearlo::AnalysisWake>{},qwen);
            std::vector<float> gain(frames,1.f);
            std::array<float,960*2> output{},tail{};
            std::array<float,960> queuedGains{};
            NSMutableArray* replies=[NSMutableArray array];
            uint64_t observedReplies=0,sourceOutputFrames=0;
            double maxCallbackLateMs=0,maxStereoError=0;
            const auto loadStart=Clock::now();
            while(stats.state.load()==hearlo::DetectorState::configuring) {
                pipeline->poll();
                require(Clock::now()-loadStart<std::chrono::seconds(95),"Configuration deadline exceeded");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            require(stats.state.load()!=hearlo::DetectorState::failed,stats.errorMessage().c_str());
            require(worker.statistics().ready && !worker.statistics().schedulingStatus && !worker.statistics().workgroupStatus,
                    "Playback worker scheduling failed");
            const double configurationMs=std::chrono::duration<double,std::milli>(Clock::now()-loadStart).count();
            unsigned switchStep=0;
            NSMutableArray* selections=[NSMutableArray array];
            const auto origin=Clock::now();
            auto pump=[&] {
                for(unsigned work=0;work<64;++work){
                    pipeline->poll();
                    const auto complete=stats.completed.load();
                    if(complete!=observedReplies){
                        const auto timing=stats.requestTiming->snapshot();
                        [replies addObject:@{@"completed":@(complete),@"captured48":@(playback->statistics().capturedFrames),
                            @"seconds":@(std::chrono::duration<double>(Clock::now()-origin).count()),
                            @"round_trip_us":@(timing.lastReply.roundTripUS),@"service_wall_us":@(timing.lastReply.processingWallUS),
                            @"submitted_spans":@(stats.submittedSpans.load())}];
                        observedReplies=complete;
                    }
                    if(!pipeline->canRead())return;
                    hearlo::AnalysisChunk chunk{};
                    const auto read=analysis.read(chunk);
                    if(read==hearlo::AnalysisRead::empty)return;
                    if(read!=hearlo::AnalysisRead::ready)continue;
                    // Drain playback after EOF without giving invented tail samples to the model.
                    const uint64_t maximum=chunk.sourceOrigin<frames?(frames-chunk.sourceOrigin+2)/3:0;
                    if(chunk.firstSample>=maximum)continue;
                    chunk.frames=static_cast<uint32_t>(std::min<uint64_t>(chunk.frames,maximum-chunk.firstSample));
                    pipeline->consume(chunk);
                }
            };
            for(uint64_t start=0;start<frames+totalDelay;start+=quantum){
                if (switchModels && ((switchStep==0 && start>=2*48000) || (switchStep==1 && start>=4*48000))) {
                    pipeline.reset();
                    const bool selected=++switchStep==2;
                    pipeline=std::make_unique<hearlo::DetectorPipeline>(analysis,*playback,stats,threshold,1+switchStep*2,targetGain,
                        std::shared_ptr<hearlo::AnalysisWake>{},selected);
                    [selections addObject:@{@"source48":@(start), @"qwen":@(selected)}];
                }
                const auto deadline=origin+std::chrono::duration<double>(double(start+quantum)/48000);
                while(Clock::now()<deadline){pump();std::this_thread::sleep_for(std::chrono::microseconds(100));}
                maxCallbackLateMs=std::max(maxCallbackLateMs,std::chrono::duration<double,std::milli>(Clock::now()-deadline).count());
                const float* samples=start<frames?input.data()+start*2:tail.data();
                require(playback->exchange(samples,output.data(),quantum,mach_absolute_time()),"Fixed playback callback failed");
                const auto finishDeadline=Clock::now()+std::chrono::seconds(1);
                while(playback->statistics().generatedFrames<start+quantum && !worker.statistics().workgroupStatus &&
                      playback->statistics().fault==hearlo::PlaybackFault::none && Clock::now()<finishDeadline) {
                    pump();std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                require(playback->statistics().generatedFrames==start+quantum && !worker.statistics().workgroupStatus &&
                        playback->statistics().fault==hearlo::PlaybackFault::none,"Playback worker failed or missed its deadline");
                for(uint32_t k=0;k<quantum;++k){
                    const uint64_t index=start+k;
                    if(index<totalDelay){require(output[k*2]==0&&output[k*2+1]==0,"Startup delay changed");continue;}
                    const uint64_t source=index-totalDelay;
                    if(source>=frames)continue;
                    const float a=input[source*2],b=input[source*2+1];
                    const float value=queuedGains[k];
                    require(std::isfinite(value)&&value>=0&&value<=1,"Output gain is outside its bound");
                    gain[source]=value;
                    if(value==1)require(output[k*2]==a&&output[k*2+1]==b,"Unprocessed source PCM changed");
                    maxStereoError=std::max(maxStereoError,std::max(std::abs(double(output[k*2])-double(a)*value),std::abs(double(output[k*2+1])-double(b)*value)));
                    ++sourceOutputFrames;
                }
                std::copy_n(playback->appliedGains().data(),quantum,queuedGains.begin());
                pump();
            }
            require(sourceOutputFrames==frames&&maxStereoError<=1e-6,"Source length/order or stereo gain preservation failed");
            worker.stop();
            const auto workerStats=worker.statistics();
            require(!workerStats.workgroupStatus && !workerStats.lateIntervals && workerStats.joins==workerStats.leaves &&
                    workerStats.intervals==workerStats.finishes,"Worker deadline or lifecycle mismatch");
            const auto audio=playback->statistics();const auto dsp=playback->detectionStatistics();const auto feed=analysis.statistics();
            const auto timing=stats.requestTiming->snapshot();
            require(audio.capturedFrames==frames+totalDelay&&audio.playedFrames==frames+totalDelay,"Playback length changed");
            const auto state=stats.state.load();const auto failure=stats.errorMessage();
            const auto requests=stats.requests.load(),completed=stats.completed.load(),submitted=stats.submittedSpans.load(),unmapped=stats.unmappedSpans.load();
            pipeline.reset();
            require(stats.state.load()==hearlo::DetectorState::disabled||stats.state.load()==hearlo::DetectorState::failed,"Pipeline destruction left processing enabled");
            NSMutableArray* decisions=[NSMutableArray array],*events=[NSMutableArray array];
            if(trace){
                const auto capture=playback->effectSample.stop();
                require(capture&&!capture->overflow.load(),"Event trace overflow; results are incomplete");
                const char* statuses[]={"accepted","expired","invalid","stale_stream","stale_config"};
                for(size_t i=0;i<capture->decisionCount;++i){
                    const auto& e=capture->decisions[i];
                    [decisions addObject:@{@"epoch":@(e.epoch),@"revision":@(e.revision),
                        @"source_start":@(e.start),@"source_end":@(e.end),@"captured_cursor":@(e.captured),
                        @"played_cursor":@(e.played),@"requested_gain":@(e.gain),
                        @"status":@(statuses[static_cast<unsigned>(e.status)]),@"release_frames48":@(e.releaseFrames),@"attack_frames48":@(e.attackFrames),
                        @"gain_curve":e.instantMute ? @"instant" : e.decibelFade ? @"decibels" : @"amplitude"}];
                }
                const char* kinds[]={"request","reply","candidate"};
                for(size_t i=0;i<capture->modelEventCount;++i){
                    const auto& e=capture->modelEvents[i];
                    [events addObject:@{@"kind":@(kinds[e.kind]),@"state":@(e.state),@"epoch":@(e.epoch),
                        @"revision":@(e.revision),@"generation":@(e.generation),@"observed_host_time":@(e.hostTime),
                        @"analysis_start":@(e.first),@"analysis_end":@(e.next),@"mapped":@(e.mapped),
                        @"source_start":@(e.sourceStart),@"source_end":@(e.sourceEnd),@"request_id":@(e.requestID),
                        @"round_trip_us":@(e.roundTripUS),@"service_us":@(e.serviceUS),
                        @"consumer_wait_us":@(e.consumerUS),@"candidate_count":@(e.spans),@"error":@(e.error)}];
                }
            }
            std::ofstream gains(argv[2],std::ios::binary);gains.write(reinterpret_cast<const char*>(gain.data()),static_cast<std::streamsize>(gain.size()*sizeof(float)));gains.close();require(bool(gains),"Gain write failed");
            NSDictionary* report=@{@"model":qwen?@"qwen-metal":@"light",@"backend":@(timing.backend.c_str()),@"configuration_ms":@(configurationMs),@"input_frames48":@(frames),@"output_source_frames48":@(sourceOutputFrames),@"fixed_output_delay_frames48":@(totalDelay),
                @"processing_strength":@(strength.c_str()),@"target_gain":@(targetGain),
                @"production_playback_worker":@YES,@"render_defer_ms":@(workerStats.renderDelayUS/1000.0),
                @"render_margin_min_ms":@(workerStats.renderMarginMinUS/1000.0),@"render_work_max_ms":@(workerStats.renderWorkMaxUS/1000.0),
                @"worker_late_intervals":@(workerStats.lateIntervals),@"worker_intervals":@(workerStats.intervals),
                @"worker_finishes":@(workerStats.finishes),@"worker_workgroup_status":@(workerStats.workgroupStatus),
                @"callback_frames48":@(quantum),@"callback_late_max_ms":@(maxCallbackLateMs),@"stereo_error_max":@(maxStereoError),
                @"pipeline_state":@(static_cast<unsigned>(state)),@"failure":@(failure.c_str()),@"requests":@(requests),@"completed":@(completed),
                @"submitted_spans":@(submitted),@"unmapped_spans":@(unmapped),@"accepted_spans":@(dsp.acceptedSpans),@"expired_spans":@(dsp.expiredSpans),
                @"rejected_spans":@(dsp.rejectedSpans),@"analysis_skipped48":@(feed.skippedFrames),@"analysis_dropped48":@(feed.droppedFrames),
                @"timed_out":@(timing.timedOut),@"failed_requests":@(timing.failed),@"reply_timings":replies,
                @"backpressure_pauses":@(stats.backpressurePauses.load()),@"backpressure_recoveries":@(stats.backpressureRecoveries.load()),
                @"silence_pauses":@(stats.silencePauses.load()),@"silence_resumes":@(stats.silenceResumes.load()),
                @"trace_enabled":@(trace),@"playback_decisions":decisions,@"model_events":events,
                @"model_switches":selections,@"hardware_audio_used":@NO,@"model_tail_flush":@NO};
            NSData* encoded=[NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:nil];
            require(encoded&&[encoded writeToFile:@(argv[3]) options:NSDataWritingWithoutOverwriting error:nil],"Report write failed");
            std::cout<<"PASS frames48="<<frames<<" accepted="<<dsp.acceptedSpans<<" failure="<<failure<<'\n';
        }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
}
