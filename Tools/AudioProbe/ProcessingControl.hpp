#pragma once

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include "../../Shared/ControlHeartbeat.hpp"
#include "../../Shared/ProcessingStrength.hpp"

namespace hearlo {

// One control-thread writer; the analysis worker applies the latest request.
// A repeated resume is an explicit retry after a detector failure.
class ProcessingControl {
public:
    explicit ProcessingControl(bool enabled = true, ProcessingStrength strength = ProcessingStrength::strong, bool qwen = false)
        : value_(16 | (qwen ? 4 : 0) | strengthBits(strength) | (enabled ? 1 : 0)) {}
    uint64_t value() const noexcept { return value_.load(); }
    static uint64_t revision(uint64_t value) noexcept { return value >> 4; }
    static bool enabled(uint64_t value) noexcept { return value & 1; }
    static ProcessingStrength strength(uint64_t value) noexcept {
        if (value & 8) return ProcessingStrength::mute;
        return value & 2 ? ProcessingStrength::strong : ProcessingStrength::gentle;
    }
    static bool qwen(uint64_t value) noexcept { return value & 4; }
    void requestModel(bool selected) noexcept {
        const auto previous=value_.load();
        value_.store((revision(previous)+1)*16 | (previous&11) | (selected?4:0));
    }
    void request(bool enabled) noexcept {
        request(enabled, strength(value_.load()));
    }
    void request(bool enabled, ProcessingStrength strength) noexcept {
        const auto previous=value_.load();
        value_.store((revision(previous) + 1) * 16 | (previous & 4) |
            strengthBits(strength) | (enabled ? 1 : 0));
    }
private:
    static constexpr uint64_t strengthBits(ProcessingStrength strength) noexcept {
        return strength == ProcessingStrength::mute ? 8 : strength == ProcessingStrength::strong ? 2 : 0;
    }
    std::atomic<uint64_t> value_;
};

enum class ProcessingCommand { pause, resume, gentle, strong, mute, light, qwen, sample, finish, mark, disconnected };

// Research control pipe. Polled only on the control thread, never on an audio
// callback. One bounded read per poll prevents a noisy controller starving it.
class ProcessingControlInput {
public:
    explicit ProcessingControlInput(int descriptor, ControlHeartbeat* heartbeat = nullptr)
        : descriptor_(descriptor), flags_(fcntl(descriptor, F_GETFL)), heartbeat_(heartbeat) {
        if (flags_ < 0 || fcntl(descriptor_, F_SETFL, flags_ | O_NONBLOCK) < 0)
            throw std::runtime_error("Cannot configure processing control input");
    }
    ~ProcessingControlInput() { fcntl(descriptor_, F_SETFL, flags_); }
    ProcessingControlInput(const ProcessingControlInput&) = delete;
    ProcessingControlInput& operator=(const ProcessingControlInput&) = delete;

    template <typename Handler>
    void poll(Handler handle) {
        if (closed_) return;
        std::array<char, 64> bytes{};
        const auto count = read(descriptor_, bytes.data(), bytes.size());
        if (count < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return;
            throw std::runtime_error("Cannot read processing control input");
        }
        if (!count) {
            closed_ = true;
            size_ = 0;
            handle(ProcessingCommand::disconnected);
            return;
        }
        for (ssize_t i = 0; i < count; ++i) {
            if (bytes[i] == '\n') {
                const std::string_view command(line_.data(), size_);
                if (command == "pause") handle(ProcessingCommand::pause);
                else if (command == "resume") handle(ProcessingCommand::resume);
                else if (command == "gentle") handle(ProcessingCommand::gentle);
                else if (command == "strong") handle(ProcessingCommand::strong);
                else if (command == "mute") handle(ProcessingCommand::mute);
                else if (command == "light") handle(ProcessingCommand::light);
                else if (command == "qwen") handle(ProcessingCommand::qwen);
                else if (command == "sample") handle(ProcessingCommand::sample);
                else if (command == "finish") handle(ProcessingCommand::finish);
                else if (command == "mark") handle(ProcessingCommand::mark);
                else if (command == "ping" && heartbeat_) heartbeat_->beat();
                else throw std::runtime_error("Unknown processing control command");
                size_ = 0;
            } else {
                if (size_ == line_.size()) throw std::runtime_error("Processing control command is too long");
                line_[size_++] = bytes[i];
            }
        }
    }

private:
    const int descriptor_, flags_;
    ControlHeartbeat* const heartbeat_;
    std::array<char, 6> line_{};
    size_t size_ = 0;
    bool closed_ = false;
};

}
