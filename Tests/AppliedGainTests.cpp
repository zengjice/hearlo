#include "hearlo/DelayLine.hpp"
#include "hearlo/PlaybackFeed.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <atomic>
#include <thread>

void require(bool value,const char* text){if(!value)throw std::runtime_error(text);}

void selfCheckCounters() {
    hearlo::DelayLine line(16000, 2, 1600, 80, 160);
    line.reset(1, 1); line.setEnabled(true);
    std::array<float, 160> input{}, output{};
    std::array<float, 80> gains{};
    input.fill(0.5f);
    uint64_t expectedSignal = 0, expectedAttenuated = 0, expectedDeep = 0;
    for (uint64_t start = 0; start < 4000; start += 80) {
        if (start == 1600) require(line.submit({1,1,500,1400,.125f}), "Submit effect test");
        line.process(input.data(), output.data(), 80, gains.data());
        for (size_t k = 0; k < 80; ++k) {
            if (start+k < 1600) continue;
            ++expectedSignal;
            require(output[2*k] == 0.5f*gains[k], "Counters observe actual output gain");
            if (gains[k] < .999f) ++expectedAttenuated;
            if (gains[k] <= .5011872f) ++expectedDeep;
        }
    }
    const auto stats = line.appliedGainStatistics();
    require(stats.revision == 1 && stats.frames == expectedSignal && stats.signalFrames == expectedSignal &&
            stats.attenuatedFrames == expectedAttenuated && stats.deepFrames == expectedDeep && expectedDeep > 500 &&
            stats.acceptedSpans == 1 && stats.expiredSpans == 0, "Effect counters agree with PCM, not just commands");
    require(line.submit({1,1,500,1400,.125f}), "Submit expired command");
    line.process(input.data(),output.data(),80);
    require(line.appliedGainStatistics().expiredSpans == 1, "Late commands are counted for this revision");
    line.setConfigRevision(2); line.process(input.data(),output.data(),80);
    const auto fresh = line.appliedGainStatistics();
    require(fresh.revision == 2 && fresh.frames == 80 && fresh.acceptedSpans == 0 && fresh.expiredSpans == 0 &&
            fresh.deepFrames == 0, "New model/strength does not inherit old effect counters");
    line.reset(2,3);
    require(line.appliedGainStatistics().revision == 0, "Reset invalidates published effects until processing resumes");

    std::atomic<bool> finished{false}, consistent{true};
    std::thread reader([&] {
        while (!finished.load()) {
            const auto s = line.appliedGainStatistics();
            if (s.deepFrames > s.attenuatedFrames || s.attenuatedFrames > s.signalFrames || s.signalFrames > s.frames)
                consistent.store(false);
        }
    });
    for (uint64_t i=0;i<20000;++i) {
        if (i%20 == 0) line.setConfigRevision(3+i/20);
        line.process(input.data(),output.data(),80);
    }
    finished.store(true);reader.join();
    require(consistent.load(), "Concurrent telemetry never mixes revisions");

    line.reset(3,1);
    for (uint64_t start=0;start<2400;start+=80) {
        if (start == 1600) require(line.submit({3,1,500,1400,.125f}), "Submit old revision envelope");
        line.process(input.data(),output.data(),80);
    }
    require(line.appliedGainStatistics().deepFrames > 0, "Old configuration has an active envelope");
    line.setConfigRevision(2);line.process(input.data(),output.data(),80);
    require(output.front() < .25f && line.appliedGainStatistics().deepFrames == 0 &&
            line.appliedGainStatistics().attenuatedFrames == 0, "Old release tail is audible but cannot certify new model");
}

int main(){
    try{
        hearlo::DelayLine traced(16000,2,1600,80,160),plain(16000,2,1600,80,160);
        traced.reset(1,1);plain.reset(1,1);traced.setEnabled(true);plain.setEnabled(true);
        std::array<float,160> input{},a{},b{};std::array<float,80> gains{};unsigned attenuated=0;
        for(uint64_t start=0;start<6400;start+=80){
            if(start==1600){require(traced.submit({1,1,500,1400,.125f})&&plain.submit({1,1,500,1400,.125f}),"Submit failed");}
            if(start==4000){traced.setEnabled(false);plain.setEnabled(false);}
            if(start==4800){traced.setConfigRevision(2);plain.setConfigRevision(2);}
            traced.process(input.data(),a.data(),80,gains.data());plain.process(input.data(),b.data(),80);
            const auto effect = traced.appliedGainStatistics();
            require(effect.signalFrames == 0 && effect.attenuatedFrames == 0 && effect.deepFrames == 0,
                    "Attenuation on silence is not reported as effective processing");
            require(a==b,"Tracing changed original output");
            for(unsigned k=0;k<80;++k){require(a[k*2]==0&&a[k*2+1]==0,"Zero audio changed");if(start+k>=1600&&gains[k]<1)++attenuated;}
        }
        require(attenuated>500,"Trace failed to reveal gain on inaudible zero samples");
        hearlo::PlaybackFeed feed(48000,240,4800);feed.setProcessingEnabled(true);
        std::array<float,480> ones{},output{};ones.fill(1);std::array<float,240> queued{};unsigned seen=0;
        for(uint64_t start=0;start<12000;start+=240){
            if(start==2400)require(feed.submitDetection({1,1,500,1500,.125f}),"Playback submit failed");
            require(feed.exchange(ones.data(),output.data(),240),"Playback callback failed");
            require(feed.process()==hearlo::PlaybackRead::processed,"Playback processing failed");
            for(unsigned k=0;k<240;++k){require(output[k*2]==queued[k]&&output[k*2+1]==queued[k],"Normalized gain trace differs from queued actual output");if(start+k>=5040&&queued[k]<1)++seen;}
            std::copy_n(feed.appliedGains().data(),240,queued.begin());
        }
        require(seen>500,"Playback test did not exercise actual attenuation");
        selfCheckCounters();
        std::cout<<"PASS zero-signal gain observability,trace/output parity and actual playback queue timing\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
