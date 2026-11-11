#include "../Detector/Qwen/QwenDetector.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
int main(int argc,char** argv) {
    try {
        if(argc!=5) throw std::runtime_error("mode model-directory input-f32 output");
        std::ifstream input(argv[3],std::ios::binary|std::ios::ate);
        auto bytes=input.tellg();if(bytes<=0 || bytes%4) throw std::runtime_error("Invalid PCM file");
        std::vector<float> pcm(size_t(bytes)/4);input.seekg(0);input.read(reinterpret_cast<char*>(pcm.data()),bytes);
        if(std::string(argv[1])=="frontend") {
            hearlo::QwenFrontend frontend(std::string(argv[2])+"/qwen-frontend.bin");
            auto mel=frontend.extract(pcm);std::ofstream out(argv[4],std::ios::binary);
            out.write(reinterpret_cast<char*>(mel.data()),mel.size()*sizeof(float));return 0;
        }
        const auto start=std::chrono::steady_clock::now();
        hearlo::QwenDetector detector(argv[2],std::pow(10.f,-9.f/20));
        std::cerr<<"backend="<<detector.backend()<<" load_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
        std::ofstream out(argv[4]);out<<std::setprecision(17);
        const int passes=std::string(argv[1])=="reset"?2:1;
        for(int pass=0;pass<passes;++pass) {
            detector.reset(pass*100000);
            for(size_t offset=0;offset+320<=pcm.size();offset+=320) {
                auto before=std::chrono::steady_clock::now();auto batch=detector.process(pcm.data()+offset,320);
                auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-before).count();
                if(detector.nextSample()!=pass*100000+offset+320) throw std::runtime_error("Timeline mismatch");
                for(uint32_t k=0;k<batch.count;++k) {
                    const auto& f=batch.frames[k];
                    out<<pass<<","<<offset+320<<","<<f.cell<<","<<f.probability<<","<<bool(f.span)<<","<<(f.span?f.span->startSample:0)<<","<<(f.span?f.span->endSample:0)<<","<<us<<"\n";
                }
            }
        }
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<"\n";return 1; }
}
