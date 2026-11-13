#include "../Tools/AudioProbe/EffectSampleWriter.hpp"
#include "hearlo/PlaybackFeed.hpp"
#include "../Bridge/PlaybackWatchdog.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <thread>

static void require(bool value,const char* message) { if (!value) throw std::runtime_error(message); }

static void alignedPlayback() {
    hearlo::PlaybackFeed actual(48000,480,4800),reference(48000,480,4800);
    actual.setProcessingEnabled(true);reference.setProcessingEnabled(true);
    std::array<float,960> input{},output{},expected{};
    for (uint64_t b=0;b<135;++b) {
        for (size_t i=0;i<480;++i) { input[i*2]=std::sin((b*480+i)*.001);input[i*2+1]=input[i*2]*.5f; }
        if (b==20) {
            actual.effectSample.start(std::make_unique<hearlo::EffectSampleData>(48000,2,1));
            for (const hearlo::DetectionSpan span: {hearlo::DetectionSpan{1,1,9000,9600,.25f},
                 {1,1,1000,2000,.25f},{2,1,9000,9600,.25f},{1,9,9000,9600,.25f}}) {
                actual.submitDetection(span);reference.submitDetection(span);
            }
        }
        require(actual.exchange(input.data(),output.data(),480,b+1) && reference.exchange(input.data(),expected.data(),480,b+1),"PCM exchange");
        require(actual.process()==hearlo::PlaybackRead::processed && reference.process()==hearlo::PlaybackRead::processed,"PCM process");
        require(output==expected,"Sampling must leave playback bit-for-bit unchanged");
    }
    auto data=actual.effectSample.stop();
    require(data && data->audioFrames==48000 && data->audioBlocks[0].sourceStart==4800,"Bounded capture begins on delayed source timeline");
    require(data->decisionCount==4 && data->decisions[0].status==hearlo::EffectDecisionStatus::accepted &&
        data->decisions[1].status==hearlo::EffectDecisionStatus::expired &&
        data->decisions[2].status==hearlo::EffectDecisionStatus::staleStream &&
        data->decisions[3].status==hearlo::EffectDecisionStatus::staleConfig &&
        data->decisions[0].releaseFrames==1440,"Record distinct actual decision outcomes and effective release");
    bool attenuated=false;
    for (uint64_t i=0;i<data->audioFrames;++i) {
        const float original=std::sin((4800+i)*.001);
        require(data->original[i*2]==original,"Original has exact source coordinates, not capture arrival coordinates");
        for (size_t c=0;c<2;++c) require(data->processed[i*2+c]==data->original[i*2+c]*data->gains[i],"Actual gain exactly explains processed audio");
        attenuated |= data->gains[i]<.999f;
    }
    require(attenuated && !data->overflow.load() && !actual.effectSample.active(),"Gain is observed and capture stops");
    std::cout<<"PASS aligned_source_pcm_gain_and_unchanged_playback\n";
}

static void detachConcurrency() {
    hearlo::EffectSample trace;std::atomic<bool> done{false};
    auto audio=std::thread([&]{float before[2]={.2,.4},after[2]={.1,.2},gain=.5;uint64_t n=0;
        while(!done.load()){hearlo::EffectSample::Access use(trace);if(use.data)use.data->audio(before,after,&gain,1,n++,1,1,true);}});
    auto device=std::thread([&]{float pcm[2]={.2,.4};uint64_t n=0;
        while(!done.load()){hearlo::EffectSample::Access use(trace);if(use.data)use.data->device(pcm,1,n++,1);}});
    auto model=std::thread([&]{while(!done.load()){hearlo::EffectSample::Access use(trace);if(use.data)use.data->model({});}});
    for(int i=0;i<12;++i){
        trace.start(std::make_unique<hearlo::EffectSampleData>(16000,1,1));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        auto data=trace.stop();require(data && data->audioFrames<=48000 && data->deviceFrames<=16000,"Detached data respects all capacities");
        const auto n=data->audioFrames;std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(data->audioFrames==n,"Detached data is immutable while producers continue");
    }
    done.store(true);audio.join();device.join();model.join();
    std::cout<<"PASS concurrent_start_stop_no_post_stop_writes\n";
}

static void saveAndFailure() {
    NSURL* parent=[NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString] isDirectory:YES];
    [NSFileManager.defaultManager createDirectoryAtURL:parent withIntermediateDirectories:NO attributes:nil error:nil];
    NSURL* folder=[parent URLByAppendingPathComponent:@"sample" isDirectory:YES];
    hearlo::EffectSample trace;
    {
        hearlo::EffectSampleSession session(trace,folder);
        require(![NSFileManager.defaultManager fileExistsAtPath:folder.path],"Disabled sampling creates no files");
        session.start(16000,1,@{@"stream_epoch":@1});session.wait();
        require(trace.active(),"Explicit start arms capture");
        std::array<float,960> before{},after{};std::array<float,480> gains{};
        before.fill(.2);after.fill(.1);gains.fill(.5);
        {hearlo::EffectSample::Access use(trace);use.data->audio(before.data(),after.data(),gains.data(),480,10000,123,1,true);
         use.data->device(before.data(),160,700,122);
         use.data->decision({1,1,10000,10480,14800,10000,.5f,hearlo::EffectDecisionStatus::accepted,384,false,false,144});}
        session.finish(@"user_stopped");session.wait();
        require([session.snapshot()[@"state"] isEqual:@"ready"],"Explicit stop produces a finished sample");
        NSData* wav=[NSData dataWithContentsOfURL:[[folder URLByAppendingPathComponent:@"segment-000001"] URLByAppendingPathComponent:@"original.wav"]];
        require(wav.length==44+480*2*4 && !memcmp(wav.bytes,"RIFF",4),"Float WAV header and exact payload size");
        NSTask* inspect=[NSTask new];inspect.executableURL=[NSURL fileURLWithPath:@"/usr/bin/afinfo"];
        inspect.arguments=@[[[folder URLByAppendingPathComponent:@"segment-000001"] URLByAppendingPathComponent:@"original.wav"].path];
        inspect.standardOutput=NSFileHandle.fileHandleWithNullDevice;inspect.standardError=NSFileHandle.fileHandleWithNullDevice;
        require([inspect launchAndReturnError:nil],"Launch native WAV decoder");[inspect waitUntilExit];
        require(inspect.terminationStatus==0,"Native macOS audio reader accepts exported Float32 WAV");
        NSData* json=[NSData dataWithContentsOfURL:[[folder URLByAppendingPathComponent:@"segment-000001"] URLByAppendingPathComponent:@"manifest.json"]];
        NSDictionary* manifest=[NSJSONSerialization JSONObjectWithData:json options:0 error:nil];
        require([manifest[@"status"] isEqual:@"complete"] && [manifest[@"audio_frames"] unsignedLongLongValue]==480 &&
                [manifest[@"device_frames"] unsignedLongLongValue]==160,"Metadata keeps independent device/source frame counts");
        require([manifest[@"sha256"][@"original.wav"] isEqual:hearlo::sampleSHA([[folder URLByAppendingPathComponent:@"segment-000001"] URLByAppendingPathComponent:@"original.wav"])],"Payload digest binds the actual recording");
        NSDictionary* timeline=[NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfURL:
            [[folder URLByAppendingPathComponent:@"segment-000001"] URLByAppendingPathComponent:@"timeline.json"]] options:0 error:nil];
        require([timeline[@"playback_decisions"][0][@"release_frames48"] unsignedIntValue]==384 &&
                [timeline[@"playback_decisions"][0][@"attack_frames48"] unsignedIntValue]==144,
                "Export binds the actual attack and release to its playback decision");
        session.start(16000,1,@{});session.wait();session.finish(@"controller_disconnected");session.wait();
        require([session.snapshot()[@"state"] isEqual:@"ready"],"Only one cache is replaced on explicit new capture");
    }
    NSURL* blocker=[parent URLByAppendingPathComponent:@"not-a-directory"];
    [@"x" writeToURL:blocker atomically:YES encoding:NSUTF8StringEncoding error:nil];
    {hearlo::EffectSampleSession session(trace,[blocker URLByAppendingPathComponent:@"sample"]);session.start(48000,2,@{});session.wait();
     require([session.snapshot()[@"state"] isEqual:@"failed"] && !trace.active(),"Storage failure cannot enable capture or fail audio routing");}
    {
        hearlo::EffectSampleSession session(trace,folder);session.start(48000,2,@{});session.wait();
        require(trace.active(),"Writer failure fixture is recording");
        [NSFileManager.defaultManager removeItemAtURL:folder error:nil];
        [@"occupied" writeToURL:folder atomically:YES encoding:NSUTF8StringEncoding error:nil];
        session.finish(@"user_stopped");session.wait();
        require(!trace.active() && [session.snapshot()[@"state"] isEqual:@"failed"],
                "A mid-recording disk failure stops diagnosis without throwing into audio routing or hanging shutdown");
    }
    [NSFileManager.defaultManager removeItemAtURL:parent error:nil];
    std::cout<<"PASS_local_files_hashes_explicit_capture_and_storage_failure\n";
}
static void continuousRetention() {
    NSURL* folder=[NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
    hearlo::EffectSample trace;
    {
        hearlo::EffectSampleSession session(trace,folder);session.start(48000,2,@{});session.wait();
        std::array<float,960> before{},after{};std::array<float,480> gains{};
        before.fill(.2);after.fill(.1);gains.fill(.5);uint64_t cursor=0;
        for(int segment=0;segment<9;++segment) {
            for(unsigned block=0;block<1800;++block) {
                hearlo::EffectSample::Access use(trace);require(use.data,"Continuous recording stays enabled");
                use.data->audio(before.data(),after.data(),gains.data(),480,cursor,123,1,true);
                use.data->device(before.data(),480,cursor,122);cursor+=480;
            }
            session.poll();session.wait();
            require(trace.active() && trace.frames()==0,"Rotation starts a fresh buffer without stopping capture");
            require([session.snapshot()[@"retained_segments"] intValue]==segment+1 &&
                    [session.snapshot()[@"retained_frames"] unsignedLongLongValue]==cursor,
                    "Every completed segment and its duration remain retained");
        }
        session.mark(cursor);session.finish(@"user_stopped");session.wait();
        NSDictionary* index=[NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfURL:[folder URLByAppendingPathComponent:@"session.json"]] options:0 error:nil];
        NSArray* segments=index[@"segments"];
        require(segments.count==10 && [index[@"evicted_segments"] intValue]==0 &&
                [index[@"retained_bytes"] unsignedLongLongValue]>128*1024*1024 && [index[@"mode"] isEqual:@"continuous"],
                "Recording exceeds both former retention limits without deleting any chunk");
        uint64_t next=0;bool first=true;
        for(NSDictionary* summary in segments) {
            NSURL* part=[folder URLByAppendingPathComponent:summary[@"directory"]];
            NSDictionary* m=[NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfURL:[part URLByAppendingPathComponent:@"manifest.json"]] options:0 error:nil];
            if([m[@"audio_frames"] unsignedLongLongValue]) {
                require([m[@"source_start"] unsignedLongLongValue]==next,"All source frames survive from the first segment onward");
                next=[m[@"source_end"] unsignedLongLongValue];first=false;
            }
            require([m[@"source_contiguous"] boolValue] && ![m[@"overflow"] boolValue],"Each retained chunk is complete");
        }
        require(!first && next==cursor && [index[@"markers"] count]==1,"Full source span and human marker survive retention");
        session.poll();require(!trace.active(),"Stopped diagnosis never restarts automatically");
    }
    [NSFileManager.defaultManager removeItemAtURL:folder error:nil];
    std::cout<<"PASS full_source_continuity_without_eviction\n";
}

static void lowSpacePreservesRecording() {
    static bool available=true;
    auto check=[](NSURL*,uint64_t){return available;};
    NSURL* folder=[NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
    hearlo::EffectSample trace;
    {
        hearlo::EffectSampleSession session(trace,folder,check);session.start(48000,2,@{});session.wait();
        std::array<float,960> pcm{};std::array<float,480> gains{};pcm.fill(.2);gains.fill(1);
        for(unsigned block=0;block<3600;++block) {
            {hearlo::EffectSample::Access use(trace);require(use.data,"Space fixture remains armed");
             use.data->audio(pcm.data(),pcm.data(),gains.data(),480,block*480,123,1,true);}
            if(block==1799){session.poll();session.wait();}
        }
        NSURL* first=[[folder URLByAppendingPathComponent:@"segment-000001"] URLByAppendingPathComponent:@"original.wav"];
        NSString* originalHash=hearlo::sampleSHA(first);
        available=false;session.poll();session.wait();available=true;
        require(!trace.active() && [session.snapshot()[@"state"] isEqual:@"failed"] &&
                [session.snapshot()[@"retained_segments"] intValue]==2 &&
                [session.snapshot()[@"retained_frames"] unsignedLongLongValue]==36*48000 &&
                [hearlo::sampleSHA(first) isEqual:originalHash],"Low space stops capture, flushes current data and preserves earlier bytes");
        session.poll();require(!trace.active(),"Low-space stop cannot restart itself");
    }
    [NSFileManager.defaultManager removeItemAtURL:folder error:nil];
    std::cout<<"PASS low_space_preserves_all_completed_audio\n";
}
static void rotationConcurrency() {
    hearlo::EffectSample trace;trace.start(std::make_unique<hearlo::EffectSampleData>(48000,2));
    std::atomic<bool> done{false};uint64_t produced=0,consumed=0;
    auto producer=std::thread([&]{float before[2]={.2,.4},after[2]={.1,.2},gain=.5;
        while(!done.load()) {
            {hearlo::EffectSample::Access use(trace);if(use.data)use.data->audio(before,after,&gain,1,produced++,1,1,true);}
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }});
    auto check=[&](const hearlo::EffectSampleData& data) {
        for(size_t i=0;i<data.audioBlockCount;++i) require(data.audioBlocks[i].sourceStart==consumed++,"Concurrent rotation must not miss or duplicate an audio block");
    };
    for(int i=0;i<12;++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        auto old=trace.rotate(std::make_unique<hearlo::EffectSampleData>(48000,2));check(*old);
        const auto n=old->audioFrames;std::this_thread::sleep_for(std::chrono::milliseconds(1));
        require(old->audioFrames==n,"Rotated buffers remain immutable");
    }
    done.store(true);producer.join();auto last=trace.stop();check(*last);
    require(consumed==produced && produced>0,"All produced frames survive concurrent rotation");
    std::cout<<"PASS concurrent_gapless_rotation\n";
}
static void noAudioDeadline() {
    NSURL* folder=[NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
    hearlo::EffectSample trace;
    {hearlo::EffectSampleSession session(trace,folder);session.start(48000,2,@{});session.wait();
     require(trace.active(),"Timeout fixture begins explicitly");
     session.mark(12345);
     require([session.snapshot()[@"state"] isEqual:@"ending"],"Mark transitions to bounded post-roll");
     session.mark(99999);
     require([session.snapshot()[@"marker_count"] intValue]==1,"Repeated mark cannot extend recording");
     std::this_thread::sleep_for(std::chrono::milliseconds(10100));session.poll();session.wait();
     require(!trace.active() && [session.snapshot()[@"state"] isEqual:@"ready"],"Mark stops after 10 seconds even without audio callbacks");}
    [NSFileManager.defaultManager removeItemAtURL:folder error:nil];
    std::cout<<"PASS real_10_second_post_roll_without_audio\n";
}
static void restartDeadline() {
    using Clock=std::chrono::steady_clock;
    static std::atomic<unsigned> starts{0};
    auto slowDisk=[](NSURL*,uint64_t required) {
        if(required==768*1024*1024 && starts.fetch_add(1)>0)
            std::this_thread::sleep_for(std::chrono::milliseconds(800));
        return true;
    };
    NSURL* folder=[NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]];
    hearlo::EffectSample trace;
    {
        hearlo::EffectSampleSession session(trace,folder,slowDisk);
        session.start(48000,2,@{});session.wait();session.finish(@"first_finished");session.wait();
        NSString* previous=session.snapshot()[@"session_id"];
        const auto begin=Clock::now();
        session.start(48000,2,@{});
        const double startMs=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        require(startMs<250 && !trace.active() && [session.snapshot()[@"state"] isEqual:@"preparing"],
                "Second start returns while slow storage preparation is still pending");
        NSString* current=session.snapshot()[@"session_id"];
        require(![current isEqual:previous],"Restart receives a fresh session identity immediately");
        session.start(48000,2,@{});
        require([current isEqual:session.snapshot()[@"session_id"]],"Duplicate start cannot replace pending preparation");
        session.control(47,1234);
        hearlo::PlaybackWatchdog watchdog(0);
        watchdog.observe({hearlo::WorkerEventKind::started},0);
        uint64_t frames=0;
        while(!trace.active()) {
            const double elapsed=std::chrono::duration<double>(Clock::now()-begin).count();
            require(elapsed<3,"Async preparation must eventually finish");
            watchdog.observe({hearlo::WorkerEventKind::progress,1,frames+=480},elapsed);
            session.poll();std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        require(std::chrono::duration<double>(Clock::now()-begin).count()>=.8 && starts.load()==2,
                "Slow second preparation exceeded the real watchdog limit without blocking progress");
        session.finish(@"second_finished");session.wait();
        NSDictionary* manifest=[NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfURL:
            [folder URLByAppendingPathComponent:@"segment-000001/manifest.json"]] options:0 error:nil];
        require([manifest[@"initial_control"] intValue]==47,"Changes during preparation become the initial recorded control");
        session.start(48000,2,@{});session.finish(@"controller_disconnected");session.wait();
        require(!trace.active() && [session.snapshot()[@"state"] isEqual:@"ready"] &&
                [session.snapshot()[@"retained_segments"] intValue]==0,
                "Stopping during preparation cannot arm a late recording");
        session.start(48000,2,@{});session.wait();
        require(trace.active(),"An explicitly restarted recording works after cancelled preparation");
        session.finish(@"done");session.wait();
        std::cout<<"PASS slow_second_start_progress_and_cancel start_ms="<<startMs<<'\n';
    }
    [NSFileManager.defaultManager removeItemAtURL:folder error:nil];
}
int main(int argc,char** argv){@autoreleasepool{try{
    if(argc==2 && std::string(argv[1])=="--deadline"){noAudioDeadline();return 0;}
    if(argc==2 && std::string(argv[1])=="--restart"){restartDeadline();return 0;}
    alignedPlayback();detachConcurrency();rotationConcurrency();saveAndFailure();continuousRetention();lowSpacePreservesRecording();return 0;}
    catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}}
