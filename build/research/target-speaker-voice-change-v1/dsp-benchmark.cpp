#include "signalsmith-stretch.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
    constexpr int rate = 48000, frames = 960, channels = 2;
    constexpr double tau = 6.283185307179586;
    for (int pass=0; pass<3; ++pass) for (int mode=0; mode<3; ++mode) {
        signalsmith::stretch::SignalsmithStretch<float> fx(1234);
        if (mode==0) fx.presetDefault(channels, rate);
        if (mode==1) fx.presetCheaper(channels, rate);
        if (mode==2) fx.configure(channels, 1920, 480);
        fx.setTransposeSemitones(-2);
        fx.setFormantSemitones(-1, true);
        fx.setFormantBase(175.0 / rate);
        std::vector<std::vector<float>> in(channels, std::vector<float>(frames)), out=in;
        std::vector<double> ms;
        double energy=0, phase=0;
        for (int block=0; block<1550; ++block) {
            for (int i=0;i<frames;++i) {
                double t=(block*frames+i)/double(rate);
                phase+=tau*(175+18*std::sin(tau*t*.8))/rate;
                in[0][i]=float(.15*std::sin(phase)+.08*std::sin(2*phase)+.04*std::sin(3*phase));
                in[1][i]=in[0][i]*.9f;
            }
            const auto start=std::chrono::steady_clock::now();
            fx.process(in,frames,out,frames);
            auto end=std::chrono::steady_clock::now();
            if (block>=50) ms.push_back(std::chrono::duration<double,std::milli>(end-start).count());
            for (float s:out[0]) energy+=double(s)*s;
        }
        if (!std::isfinite(energy) || energy<.001) return 1;
        std::sort(ms.begin(),ms.end());
        std::printf("%d %s %.2f %.2f %.3f %.3f %.3f\n",pass+1,
          mode==0?"default":mode==1?"cheaper":"40ms-window",1000.*fx.inputLatency()/rate,
          1000.*fx.outputLatency()/rate,ms[1424],ms[1484],ms.back());
    }
}
