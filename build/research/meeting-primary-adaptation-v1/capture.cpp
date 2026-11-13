#include "QwenDetector.hpp"
#include "hearlo/AnalysisFeed.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

std::ofstream featureFile, queryFile;
uint64_t featureOffset = 0, queryNumber = 0;

void captureFeatures(int64_t end, int64_t first, int64_t width,
                     const std::vector<float>& features, const std::vector<int64_t>& cells,
                     const std::vector<int64_t>& indices, const float* logits) {
    if (width < 1 || width > 40 || features.size() != size_t(1024 * width))
        throw std::runtime_error("Invalid captured feature geometry");
    featureFile.write(reinterpret_cast<const char*>(features.data()), features.size() * sizeof(float));
    for (size_t n = 0; n < cells.size(); ++n) {
        queryFile << queryNumber << ',' << end << ',' << first << ',' << width << ',' << featureOffset << ',' << cells[n];
        for (size_t k = 0; k < 3; ++k) queryFile << ',' << indices[n * 3 + k];
        for (size_t k = 0; k < 3; ++k) {
            const auto j = indices[n * 3 + k];
            queryFile << ',' << logits[2*j] << ',' << logits[2*j+1];
        }
        queryFile << '\n';
    }
    featureOffset += features.size();
    ++queryNumber;
    if (!featureFile || !queryFile) throw std::runtime_error("Capture write failed");
}

int main(int argc, char** argv) {
    try {
        if (argc != 4) throw std::runtime_error("model-dir manifest-tsv output-dir");
        const std::filesystem::path output(argv[3]);
        std::filesystem::create_directories(output);
        hearlo::QwenDetector detector(argv[1], std::pow(10.f,-18.f/20));
        std::ifstream manifest(argv[2]);
        if (!manifest) throw std::runtime_error("Missing capture manifest");
        std::string line;
        while (std::getline(manifest, line)) {
            std::istringstream fields(line); std::string key, format, path;
            std::getline(fields,key,'\t'); std::getline(fields,format,'\t'); std::getline(fields,path);
            if (key.empty() || path.empty()) throw std::runtime_error("Invalid capture manifest");
            auto directory=output/key;
            if (!std::filesystem::create_directory(directory)) throw std::runtime_error("Refusing to overwrite capture");
            std::ifstream input(path,std::ios::binary|std::ios::ate);
            const auto bytes=input.tellg();
            if (bytes<=0 || bytes%4) throw std::runtime_error("Invalid PCM");
            std::vector<float> raw(size_t(bytes)/4); input.seekg(0);input.read(reinterpret_cast<char*>(raw.data()),bytes);
            std::vector<float> pcm;
            if (format=="stereo48") {
                if (raw.size()%2) throw std::runtime_error("Invalid stereo PCM");
                hearlo::AnalysisFeed feed(1);
                for (size_t a=0;a<raw.size()/2;a+=960) {
                    auto n=uint32_t(std::min<size_t>(960,raw.size()/2-a));feed.submit(raw.data()+2*a,n,a);
                    hearlo::AnalysisChunk chunk{};
                    while (feed.read(chunk)==hearlo::AnalysisRead::ready) pcm.insert(pcm.end(),chunk.samples.begin(),chunk.samples.begin()+chunk.frames);
                }
                auto stats=feed.statistics();
                if (stats.droppedFrames || stats.skippedFrames || stats.segments!=1) throw std::runtime_error("AnalysisFeed continuity failed");
            } else if (format=="analysis16") pcm=std::move(raw);
            else throw std::runtime_error("Unknown PCM format");
            std::ofstream analysis(directory/"analysis16.f32",std::ios::binary);
            analysis.write(reinterpret_cast<const char*>(pcm.data()),pcm.size()*sizeof(float));
            featureFile.open(directory/"features.f32",std::ios::binary);
            queryFile.open(directory/"queries.csv");queryFile<<std::setprecision(17);
            featureOffset=queryNumber=0;detector.reset(0);
            const auto started=std::chrono::steady_clock::now();uint64_t commands=0;
            for (size_t a=0;a+320<=pcm.size();a+=320) {
                auto result=detector.process(pcm.data()+a,320);
                for (uint32_t k=0;k<result.count;++k) commands+=bool(result.frames[k].span);
            }
            featureFile.close();queryFile.close();
            std::cout<<key<<" queries="<<queryNumber<<" commands="<<commands<<" feature_bytes="<<featureOffset*4
                     <<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()<<std::endl;
        }
        return 0;
    } catch(const std::exception& error) {std::cerr<<error.what()<<std::endl;return 1;}
}
