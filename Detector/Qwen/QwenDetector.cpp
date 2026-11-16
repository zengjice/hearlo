#include "QwenDetector.hpp"
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

extern "C" {
void* hearlo_ggml_create();
void hearlo_ggml_destroy(void*);
const char* hearlo_ggml_error();
const char* hearlo_ggml_backend(void*);
int hearlo_ggml_define(void*, const char*, int, const int64_t*);
int hearlo_ggml_allocate(void*);
int hearlo_ggml_weight(void*, const char*, float*, size_t, bool);
int hearlo_ggml_forward(void*, int, int, const float*, float*);
}
namespace hearlo {
namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void checked(int status) { if (status < 0) throw std::runtime_error(hearlo_ggml_error()); }
template<class T> T read(std::ifstream& stream) {
    T value{}; stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    require(bool(stream), "Truncated Qwen model"); return value;
}
int center(int position) { return (position / 13) * 16000 + (position % 13) * 1280; }
struct Owner { int position, slot; };
const std::array<Owner, 100>& owners() {
    static const auto result = [] {
        std::array<Owner, 100> a{}; for (auto& v : a) v.position = -1;
        for (int p = 0; p < 26; ++p) for (int s = 0; s < 4; ++s) {
            int start = center(p) - 640 + s * 320;
            if (start >= 0 && start + 320 <= 32000 && a[start / 320].position < 0) a[start / 320] = {p,s};
        }
        for (const auto& v : a) require(v.position >= 0, "Invalid Qwen clock");
        return a;
    }(); return result;
}
int64_t index(int64_t cell) {
    const auto o = owners()[cell % 100]; return 4 * (26 * (cell / 100) + o.position) + o.slot;
}
}
QwenFrontend::QwenFrontend(const std::string& path) : coefficients_(400 + 128*201 + 2*201*400) {
    std::ifstream stream(path, std::ios::binary);
    stream.read(reinterpret_cast<char*>(coefficients_.data()), coefficients_.size()*sizeof(float));
    require(bool(stream) && stream.peek() == EOF, "Invalid Qwen frontend coefficients");
}
std::vector<float> QwenFrontend::extract(const std::vector<float>& pcm) const {
    require(!pcm.empty() && pcm.size() <= 32000, "Invalid Qwen prefix");
    const int length = std::max(8000, int(pcm.size()));
    const int frames = length / 160, width = ((frames + 99) / 100) * 100;
    std::vector<float> windows(400*frames), real(201*frames), imaginary(201*frames), mel(128*frames);
    for (int j = 0; j < 400; ++j) for (int t = 0; t < frames; ++t) {
        int source = t*160 + j - 200;
        if (source < 0) source = -source;
        if (source >= length) source = 2*length - source - 2;
        windows[j*frames+t] = (source < int(pcm.size()) ? pcm[source] : 0) * coefficients_[j];
    }
    const float* filters = coefficients_.data()+400;
    const float* cosine = filters+128*201;
    const float* sine = cosine+201*400;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,201,frames,400,1,cosine,400,windows.data(),frames,0,real.data(),frames);
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,201,frames,400,1,sine,400,windows.data(),frames,0,imaginary.data(),frames);
    for (size_t i=0;i<real.size();++i) real[i] = real[i]*real[i]+imaginary[i]*imaginary[i];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,128,frames,201,1,filters,201,real.data(),frames,0,mel.data(),frames);
    float maximum = -std::numeric_limits<float>::infinity();
    for (auto& value:mel) { value=std::log10(std::max(1e-10f,value)); maximum=std::max(maximum,value); }
    std::vector<float> result(128*width, 0);
    for(int m=0;m<128;++m) for(int t=0;t<frames;++t) result[m*width+t]=(std::max(mel[m*frames+t],maximum-8)+4)/4;
    return result;
}
QwenDetector::QwenDetector(const std::string& directory,float gain)
    : environment_(ORT_LOGGING_LEVEL_WARNING,"HearloQwen"),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault)),
      frontend_(directory+"/qwen-frontend.bin"),encoder_(hearlo_ggml_create(),hearlo_ggml_destroy) {
    require(bool(encoder_),hearlo_ggml_error());
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1); options.SetInterOpNumThreads(1);
    head_=Ort::Session(environment_,(directory+"/qwen-head.onnx").c_str(),options);
    const auto outputShape=head_.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    require(outputShape.size()==4 && outputShape[0]==1 && outputShape[2]==4 && outputShape[3]==4,
            "Expected original-entry and continuation Qwen heads");
    std::ifstream stream(directory+"/qwen-encoder.bin",std::ios::binary);
    char magic[4]{}; stream.read(magic,4);
    require(std::memcmp(magic,"HQW1",4)==0 && read<uint32_t>(stream)==230,"Invalid Qwen weights");
    struct Weight { std::string name; std::streampos offset; size_t elements; };
    std::vector<Weight> weights;
    for(int i=0;i<230;++i) {
        const auto length=read<uint32_t>(stream),rank=read<uint32_t>(stream);
        require(length>0 && length<128 && rank>0 && rank<=4,"Invalid Qwen tensor header");
        std::string name(length,'\0');stream.read(name.data(),length);
        std::array<int64_t,4> shape{};size_t elements=1;
        for(uint32_t k=0;k<rank;++k) {
            shape[k]=read<int64_t>(stream);require(shape[k]>0 && shape[k]<=100000,"Invalid Qwen tensor shape");
            elements*=shape[k];require(elements<=50000000,"Oversized Qwen tensor");
        }
        checked(hearlo_ggml_define(encoder_.get(),name.c_str(),rank,shape.data()));
        weights.push_back({name,stream.tellg(),elements}); stream.seekg(elements*sizeof(float),std::ios::cur);
    }
    require(stream.peek()==EOF,"Unexpected Qwen weight data");stream.clear();
    checked(hearlo_ggml_allocate(encoder_.get()));
    for(const auto& weight:weights) {
        std::vector<float> data(weight.elements);stream.seekg(weight.offset);
        stream.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(float));
        require(bool(stream),"Missing Qwen tensor payload");
        checked(hearlo_ggml_weight(encoder_.get(),weight.name.c_str(),data.data(),data.size()*sizeof(float),true));
    }
    // Compile all native prefix shapes before accepting live audio. Routing stays dry while loading.
    std::vector<float> mel(128*200),encoded(26*1024);
    for(int valid=50;valid<=200;valid+=2) {
        checked(hearlo_ggml_forward(encoder_.get(),valid<=100?100:200,valid,mel.data(),encoded.data()));
    }
    configure(gain);reset(0);
}
void QwenDetector::configure(float gain) {
    require(std::isfinite(gain)&&gain>0&&gain<=1,"Invalid Qwen gain"); gain_=gain;
}
void QwenDetector::reset(uint64_t firstSample) { origin_=firstSample;samples_=0;pcm_.clear();history_.clear();confirmation_.reset(); }
const char* QwenDetector::backend() const { return hearlo_ggml_backend(encoder_.get()); }
int64_t QwenDetector::ready(int64_t cell) {
    require(cell>=0,"Invalid Qwen cell");
    const auto o=owners()[cell%100];
    return cell/100*32000+((std::max(int(cell%100+1)*320,center(o.position)+1)+319)/320)*320;
}
std::vector<float> QwenDetector::encode(const std::vector<float>& pcm) {
    auto mel=frontend_.extract(pcm);int valid=std::max(8000,int(pcm.size()))/160;
    int positions=13*(valid/100)+(valid%100+7)/8;
    std::vector<float> value(positions*1024);
    int result=hearlo_ggml_forward(encoder_.get(),int(mel.size()/128),valid,mel.data(),value.data());
    checked(result); require(result==positions,"Invalid Qwen feature shape");
    return value;
}
QwenBatch QwenDetector::process(const float* input,uint32_t count) {
    require(input && (count==160 || count==320),"Invalid Qwen audio packet");
    // 10 ms packets are supported; no inference until a whole 20 ms cell has arrived.
    QwenBatch result;
    for(uint32_t offset=0;offset<count;offset+=160) {
        if(pcm_.size()==32000) pcm_.clear();
        for(uint32_t i=offset;i<offset+160;++i) {
            require(std::isfinite(input[i]),"Non-finite Qwen input");
            pcm_.push_back(std::nearbyint(input[i]*32768.f)/32768.f);
        }
        samples_+=160;if(samples_%320) continue;
        std::vector<int64_t> cells;
        const auto end=int64_t(samples_);
        for(int64_t k=std::max(int64_t(2),end/320-5);k<end/320;++k)
            if(std::max({ready(k-2),ready(k-1),ready(k)})==end) cells.push_back(k);
        if(cells.empty()) continue;
        const int64_t block=(end-1)/32000;
        auto current=encode(pcm_);
        int real=0;while(real<int(current.size()/1024) && center(real)<int(pcm_.size())) ++real;
        int64_t first=std::max(int64_t(0),index(cells.front()-2)/4-28),last=index(cells.back())/4+1;
        const int64_t width=last-first;
        std::vector<float> features(1024*width);
        for(int64_t p=first;p<last;++p) {
            const auto& source=p/26==block?current:history_.at(p/26);
            require(p/26!=block || p%26<real,"Unobserved Qwen feature");
            for(int channel=0;channel<1024;++channel) features[channel*width+p-first]=source[(p%26)*1024+channel];
        }
        std::array<int64_t,3> shape{1,1024,width};
        auto tensor=Ort::Value::CreateTensor<float>(memory_,features.data(),features.size(),shape.data(),shape.size());
        const char* inputs[]={"features"}; const char* outputs[]={"logits"};
        auto output=head_.Run(Ort::RunOptions{nullptr},inputs,&tensor,1,outputs,1);
        require(output[0].GetTensorTypeAndShapeInfo().GetShape()==std::vector<int64_t>({1,width,4,4}),"Invalid guarded head shape");
        const auto* logits=output[0].GetTensorData<float>();
        for(auto cell:cells) {
            require(result.count<result.frames.size(),"Qwen command limit exceeded");
            auto& frame=result.frames[result.count++];frame.cell=cell;
            std::array<double,3> original{},continuation{};
            for(auto k=cell-2;k<=cell;++k) {
                const auto j=4*(index(k)-4*first);
                const double a=double(logits[j+1])-double(logits[j]);
                const double b=double(logits[j+3])-double(logits[j+2]);
                require(std::isfinite(a)&&std::isfinite(b),"Non-finite guarded Qwen output");
                original[k-(cell-2)]=1/(1+std::exp(-a));
                continuation[k-(cell-2)]=1/(1+std::exp(-b));
            }
            frame.probability=confirmation_.observe(cell,original,continuation);
            if(frame.probability>=acceptancePoint) frame.span=DetectorSpan{origin_+uint64_t((cell-2)*320),origin_+uint64_t(cell*320),gain_};
        }
        if(pcm_.size()==32000) history_[block]=std::move(current);
        while(!history_.empty() && history_.begin()->first<block-2) history_.erase(history_.begin());
    }
    return result;
}
}
