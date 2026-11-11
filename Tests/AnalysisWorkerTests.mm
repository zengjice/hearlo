#define main audioProbeMainForAnalysisTests
#include "../Tools/AudioProbe/main.mm"
#undef main
#include <iostream>

struct StopAnalysisOnExit {
    AnalysisWorker& analysis;
    ~StopAnalysisOnExit(){analysis.stop();}
};
static void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
template<typename Predicate>static void await(Predicate ready,const char* message){
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    while(!ready()&&std::chrono::steady_clock::now()<until)std::this_thread::sleep_for(std::chrono::microseconds(100));
    require(ready(),message);
}
static void inputNotifications(){
    unsigned notifications=0;
    hearlo::AnalysisFeed feed(1,[](void* context)noexcept{++*static_cast<unsigned*>(context);},&notifications);
    std::array<float,1024> in{};hearlo::AnalysisChunk chunk{};
    feed.submit(in.data(),0,0);require(notifications==0,"Empty submit must not wake analysis");
    for(unsigned b=0;b<10;++b)feed.submit(in.data(),512,b*512);
    require(notifications==10,"One notification per nonempty submit, including full-queue protection");
    require(feed.pendingBlocks()==16&&feed.statistics().droppedFrames==1024,"Notification must not enlarge the queue");
    while(feed.read(chunk)!=hearlo::AnalysisRead::empty){}
    require(notifications==10,"Read never calls the producer notification");
    std::cout<<"PASS input_notification_contract\n";
}
static void idleStopAndControl(){
    for(int i=0;i<100;++i){
        AnalysisWorker analysis(0,1);hearlo::PlaybackFeed playback(48000,512,0,analysis.feed());
        hearlo::ProcessingControl control(false);StopAnalysisOnExit stop{analysis};
        analysis.start(playback,std::nullopt,control);analysis.stop();analysis.stop();
        require(analysis.feed()->statistics().offeredFrames==0,"Idle stop must not manufacture audio");
    }
    std::cout<<"PASS idle_stop_and_repeated_stop\n";
#ifdef HEARLO_WITH_DETECTOR
    AnalysisWorker analysis(0,1);hearlo::PlaybackFeed playback(48000,512,0,analysis.feed());
    hearlo::ProcessingControl control(false);StopAnalysisOnExit stop{analysis};analysis.start(playback,.8f,control);
    for(int i=0;i<50;++i){
        control.request(false);analysis.wake();
        await([&]{return [analysis.snapshot()[@"detector"][@"applied_control_revision"] unsignedLongLongValue]==hearlo::ProcessingControl::revision(control.value());},
            "Pause must apply without any input or model request");
    }
    analysis.stop();require([analysis.snapshot()[@"detector"][@"requests"] unsignedLongLongValue]==0,"No model work on idle pause");
    std::cout<<"PASS control_wakes_without_audio\n";
#endif
}
static void actualPlaybackWorker(){
    constexpr uint32_t rate=48000,quantum=512,blocks=96;
    AnalysisWorker analysis(0,1);hearlo::PlaybackFeed playback(rate,quantum,0,analysis.feed());
    hearlo::ProcessingControl control(false);StopAnalysisOnExit stop{analysis};analysis.start(playback,std::nullopt,control);
    hearlo::PlaybackWorker worker(playback,rate,quantum,0,true);
    await([&]{return worker.statistics().ready;},"Playback scheduling must initialize");
    require(!worker.statistics().schedulingStatus&&!worker.statistics().workgroupStatus,"Real workgroup must be available");
    mach_timebase_info_data_t timebase{};require(mach_timebase_info(&timebase)==KERN_SUCCESS,"Clock available");
    const uint64_t period=1000000000ULL*quantum*timebase.denom/rate/timebase.numer;
    uint64_t next=mach_absolute_time();std::array<float,quantum*2> in{},out{};
    for(uint32_t b=0;b<blocks;++b){
        mach_wait_until(next);const auto captured=mach_absolute_time();next=captured+period;
        for(uint32_t i=0;i<quantum;++i){in[i*2]=.001f*(b+1);in[i*2+1]=-.5f*in[i*2];}
        require(playback.exchange(in.data(),out.data(),quantum,captured),"Callback must keep exchanging frames");
        for(uint32_t i=0;i<quantum;++i){const float expected=b?.001f*b:0;
            require(out[i*2]==expected&&out[i*2+1]==-.5f*expected,"Notification must preserve actual output PCM");}
        await([&]{return playback.statistics().generatedFrames>=(b+1)*quantum||worker.statistics().workgroupStatus;},"Playback produces each block");
        require(!worker.statistics().workgroupStatus,"Notification must not miss the actual playback deadline");
    }
    worker.stop();analysis.stop();
    const auto p=playback.statistics();const auto a=analysis.feed()->statistics();const auto w=worker.statistics();
    require(p.capturedFrames==blocks*quantum&&p.playedFrames==p.capturedFrames&&p.normalizedFrames==p.capturedFrames&&p.generatedFrames==p.capturedFrames,"Terminal playback frames conserve");
    require(a.offeredFrames==p.capturedFrames&&a.processedFrames==a.offeredFrames&&!a.droppedFrames&&!a.skippedFrames,"Analysis drains all input before stop");
    require(analysis.valid()&&!w.lateIntervals&&w.joins==1&&w.leaves==1&&w.intervals==blocks&&w.finishes==blocks,"Analysis mapping and workgroup lifecycle remain valid");
    std::cout<<"PASS actual_realtime_producer_and_pcm\n";
}
static void headsetProductionContext(){
    for(const uint32_t rate:{8000U,16000U,24000U,32000U}){
        const auto quantum=rate/50;
        hearlo::ProcessingControl control(false);
        Context context(rate,quantum,4800,true,0,0,1,true,std::nullopt,control);
        context.inputSelection={0,1};context.outputLayout.channels=1;
        context.playback.effectSample.start(std::make_unique<hearlo::EffectSampleData>(rate,1,1));
        await([&]{return context.worker.statistics().ready;},"Production headset worker must initialize");
        require(!context.worker.statistics().schedulingStatus&&!context.worker.statistics().workgroupStatus,
                "Production headset context establishes its real workgroup");
        std::vector<float> input(quantum*2),output(quantum);
        for(uint32_t i=0;i<quantum;++i){input[i*2]=.2f;input[i*2+1]=.4f;}
        AudioBufferList source{},destination{};
        const auto monoBytes=quantum*static_cast<UInt32>(sizeof(float));
        source.mNumberBuffers=1;source.mBuffers[0]={2,monoBytes*2,input.data()};
        destination.mNumberBuffers=1;destination.mBuffers[0]={1,monoBytes,output.data()};
        mach_timebase_info_data_t timebase{};require(mach_timebase_info(&timebase)==KERN_SUCCESS,"Headset clock available");
        const uint64_t period=1000000000ULL*quantum*timebase.denom/rate/timebase.numer;
        uint64_t next=mach_absolute_time();
        for(uint32_t block=0;block<16;++block){
            mach_wait_until(next);
            AudioTimeStamp stamp{};stamp.mFlags=kAudioTimeStampHostTimeValid;stamp.mHostTime=mach_absolute_time();
            next=stamp.mHostTime+period;
            require(audioCallback(0,&stamp,&source,nullptr,&destination,nullptr,&context)==noErr,
                    "Production callback accepts a mono output and stereo app source");
            await([&]{return context.worker.statistics().workgroupStatus||
                context.playback.statistics().generatedFrames>=(block+1)*quantum;},"Production worker processes each headset block");
            require(!context.worker.statistics().workgroupStatus&&context.layoutErrors.load()==0&&
                context.playback.statistics().fault==hearlo::PlaybackFault::none,"Production headset route remains healthy");
            if(block>=9)for(float value:output)require(std::abs(value-.3f)<1e-6,
                "Actual mono output retains both source channels after fixed buffering and conversion");
        }
        context.stopWorker();
        auto sample=context.playback.effectSample.stop();
        require(sample && sample->deviceFrames==16*quantum && sample->audioFrames==16*960-4800,
                "Real callback sampling uses separate device and aligned DSP clocks");
        for(uint64_t i=0;i<sample->audioFrames;++i)for(size_t c=0;c<2;++c)
            require(sample->processed[i*2+c]==sample->original[i*2+c]*sample->gains[i],
                    "Live worker capture preserves exact source/gain/processed correspondence");
        for(uint64_t i=9*quantum;i<sample->deviceFrames;++i)
            require(std::abs(sample->deviceOutput[i]-.3f)<1e-6,"Recorded mono device output equals callback audio");
        require(context.frames.load()==16*quantum&&context.nonzeroOutputFrames.load()>0&&
            context.analysis->feed()->statistics().processedFrames==16*960,
            "Production callback, analysis and playback use consistent device/48kHz clocks");
        std::cout<<"PASS production_headset_context rate="<<rate<<" channels=1 hardware_io=false\n";
    }
}
int main(){@autoreleasepool{try{inputNotifications();idleStopAndControl();actualPlaybackWorker();headsetProductionContext();return 0;}
    catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}}}
