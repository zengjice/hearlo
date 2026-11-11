#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string error;
constexpr int D = 896, H = 14, L = 18;

void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

struct Graph {
    ggml_context * ctx = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * output = nullptr;
    int positions = 0;
    ~Graph() {
        if (alloc) ggml_gallocr_free(alloc);
        if (ctx) ggml_free(ctx);
    }
};

struct Model {
    ggml_backend_t gpu = nullptr;
    ggml_context * weights = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::map<std::string, ggml_tensor *> tensors;
    std::map<std::pair<int, int>, std::unique_ptr<Graph>> graphs;

    Model() {
        gpu = ggml_backend_metal_init();
        require(gpu != nullptr, "Metal backend unavailable");
        weights = ggml_init({2 * 1024 * 1024, nullptr, true});
        require(weights != nullptr, "weight metadata allocation failed");
    }
    ~Model() {
        graphs.clear();
        if (buffer) ggml_backend_buffer_free(buffer);
        if (weights) ggml_free(weights);
        if (gpu) ggml_backend_free(gpu);
    }
    ggml_tensor * w(const std::string & name) { return tensors.at(name); }
    ggml_tensor * mm(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
        auto * result = ggml_mul_mat(ctx, a, b);
        require(ggml_prec_set_acc(result, GGML_PREC_F32), "F32 matmul accumulation unsupported");
        return result;
    }
    ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, const std::string & name) {
        return ggml_add(ctx, mm(ctx, w(name + ".weight"), x), w(name + ".bias"));
    }
    ggml_tensor * norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), w(name + ".weight")), w(name + ".bias"));
    }
    ggml_tensor * conv(ggml_context * ctx, ggml_tensor * x, int layer) {
        auto prefix = "a.conv2d." + std::to_string(layer);
        auto * kernel = w(prefix + ".weight");
        // ggml_conv_2d normally stages FP16 patches even for F32 weights.
        // Keep this control F32 throughout, with the same upstream convolution layout.
        auto * patches = ggml_im2col(ctx, kernel, x, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F32);
        auto * result = mm(ctx,
            ggml_reshape_2d(ctx, patches, patches->ne[0], patches->ne[1] * patches->ne[2] * patches->ne[3]),
            ggml_reshape_2d(ctx, kernel, kernel->ne[0] * kernel->ne[1] * kernel->ne[2], kernel->ne[3]));
        result = ggml_reshape_4d(ctx, result, patches->ne[1], patches->ne[2], patches->ne[3], kernel->ne[3]);
        result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));
        result = ggml_add(ctx, result, ggml_reshape_4d(ctx, w(prefix + ".bias"), 1, 1, kernel->ne[3], 1));
        return ggml_gelu_erf(ctx, result);
    }
    Graph & graph(int width, int valid) {
        require((width == 100 || width == 200) && valid > 0 && valid <= width, "invalid prefix shape");
        const int positions = 13 * (valid / 100) + ((valid % 100) + 7) / 8;
        auto key = std::make_pair(width, positions);
        auto found = graphs.find(key);
        if (found != graphs.end()) return *found->second;
        auto g = std::make_unique<Graph>();
        g->ctx = ggml_init({16 * 1024 * 1024, nullptr, true});
        require(g->ctx != nullptr, "graph metadata allocation failed");
        auto * ctx = g->ctx;
        g->graph = ggml_new_graph_custom(ctx, 4096, false);
        g->input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 128);
        ggml_set_input(g->input);
        const int chunks = width / 100;
        auto * x = ggml_view_4d(ctx, g->input, 100, 128, 1, chunks,
                               width * sizeof(float), 100 * sizeof(float), 100 * sizeof(float), 0);
        x = ggml_cont(ctx, x);
        for (int i = 1; i <= 3; ++i) x = conv(ctx, x, i);
        require(x->ne[0] == 13 && x->ne[1] == 16 && x->ne[2] == 480, "unexpected CNN layout");
        x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        x = ggml_reshape_2d(ctx, x, 7680, 13 * chunks);
        x = mm(ctx, w("a.conv_out.weight"), x);
        x = ggml_add(ctx, x, ggml_repeat(ctx, w("a.position_embd.weight"), x));
        g->positions = 13 * (valid / 100) + ((valid % 100) + 7) / 8;
        // A single prefix has complete chunks followed by one partial chunk.
        // Its valid indices are precisely the contiguous leading positions.
        x = ggml_view_2d(ctx, x, D, g->positions, x->nb[1], 0);
        const int n = g->positions;
        for (int i = 0; i < L; ++i) {
            auto prefix = "a.blk." + std::to_string(i);
            auto * residual = x;
            auto * qkv = linear(ctx, norm(ctx, x, prefix + ".ln1"), prefix + ".attn_qkv");
            auto view = [&](int part) {
                return ggml_view_3d(ctx, qkv, D / H, H, n,
                    (D / H) * sizeof(float), qkv->nb[1], part * D * sizeof(float));
            };
            auto * q = ggml_permute(ctx, view(0), 0, 2, 1, 3);
            auto * k = ggml_permute(ctx, view(1), 0, 2, 1, 3);
            auto * v = ggml_cont(ctx, ggml_permute(ctx, view(2), 1, 2, 0, 3));
            auto * attention = ggml_soft_max_ext(ctx, mm(ctx, k, q), nullptr, 0.125f, 0.0f);
            auto * attended = ggml_permute(ctx, mm(ctx, v, attention), 0, 2, 1, 3);
            attended = ggml_cont_2d(ctx, attended, D, n);
            x = ggml_add(ctx, residual, linear(ctx, attended, prefix + ".attn_out"));
            residual = x;
            auto * ff = ggml_gelu_erf(ctx, linear(ctx, norm(ctx, x, prefix + ".ln2"), prefix + ".ffn_up"));
            x = ggml_add(ctx, residual, linear(ctx, ff, prefix + ".ffn_down"));
        }
        x = norm(ctx, x, "a.post_ln");
        x = ggml_gelu_erf(ctx, linear(ctx, x, "mm.a.mlp.1"));
        g->output = linear(ctx, x, "mm.a.mlp.2");
        ggml_set_output(g->output);
        ggml_build_forward_expand(g->graph, g->output);
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); ++i) {
            require(ggml_backend_supports_op(gpu, ggml_graph_node(g->graph, i)), "graph contains unsupported Metal operator");
        }
        g->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        require(g->alloc != nullptr && ggml_gallocr_alloc_graph(g->alloc, g->graph), "Metal graph allocation failed");
        auto & result = *g;
        graphs.emplace(key, std::move(g));
        return result;
    }
};

template<class F> int checked(F fn) {
    try { fn(); return 0; }
    catch (const std::exception & e) { error = e.what(); return -1; }
}
}

extern "C" {
const char * hearlo_ggml_error() { return error.c_str(); }
void * hearlo_ggml_create() {
    try { return new Model(); }
    catch (const std::exception & e) { error = e.what(); return nullptr; }
}
void hearlo_ggml_destroy(void * ptr) { delete static_cast<Model *>(ptr); }
const char * hearlo_ggml_backend(void * ptr) { return ggml_backend_name(static_cast<Model *>(ptr)->gpu); }
int hearlo_ggml_define(void * ptr, const char * name, int ndim, const int64_t * ne) {
    return checked([&] {
        auto & model = *static_cast<Model *>(ptr);
        require(!model.buffer && ndim > 0 && ndim <= 4, "invalid weight definition");
        auto * tensor = ggml_new_tensor(model.weights, GGML_TYPE_F32, ndim, ne);
        ggml_set_name(tensor, name);
        require(model.tensors.emplace(name, tensor).second, "duplicate weight name");
    });
}
int hearlo_ggml_allocate(void * ptr) {
    return checked([&] {
        auto & model = *static_cast<Model *>(ptr);
        require(model.tensors.size() == 230 && !model.buffer, "wrong packed tensor count");
        model.buffer = ggml_backend_alloc_ctx_tensors(model.weights, model.gpu);
        require(model.buffer != nullptr, "weight buffer allocation failed");
    });
}
int hearlo_ggml_weight(void * ptr, const char * name, float * data, size_t bytes, bool upload) {
    return checked([&] {
        auto & model = *static_cast<Model *>(ptr);
        auto * tensor = model.w(name);
        require(model.buffer && ggml_nbytes(tensor) == bytes, "wrong weight payload size");
        if (upload) ggml_backend_tensor_set(tensor, data, 0, bytes);
        else ggml_backend_tensor_get(tensor, data, 0, bytes);
    });
}
int hearlo_ggml_forward(void * ptr, int width, int valid, const float * mel, float * output) {
    int positions = -1;
    int status = checked([&] {
        auto & model = *static_cast<Model *>(ptr);
        auto & g = model.graph(width, valid);
        ggml_backend_tensor_set(g.input, mel, 0, width * 128 * sizeof(float));
        require(ggml_backend_graph_compute(model.gpu, g.graph) == GGML_STATUS_SUCCESS, "Metal graph execution failed");
        ggml_backend_tensor_get(g.output, output, 0, ggml_nbytes(g.output));
        positions = g.positions;
    });
    return status == 0 ? positions : -1;
}
int hearlo_ggml_graph_nodes(void * ptr, int width, int valid) {
    return ggml_graph_n_nodes(static_cast<Model *>(ptr)->graph(width, valid).graph);
}
}
