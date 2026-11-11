#pragma once

#include <cerrno>
#include <stdexcept>
#include <system_error>
#include <sys/event.h>
#include <unistd.h>

namespace hearlo {

class ProcessExitWatch {
public:
    explicit ProcessExitWatch(pid_t pid) {
        if (pid <= 0) throw std::invalid_argument("Target process ID must be positive");
        queue_ = kqueue();
        if (queue_ < 0) throw std::system_error(errno, std::generic_category(), "Create process exit queue");
        struct kevent change;
        EV_SET(&change, pid, EVFILT_PROC, EV_ADD | EV_ONESHOT, NOTE_EXIT, 0, nullptr);
        if (kevent(queue_, &change, 1, nullptr, 0, nullptr) < 0) {
            const int error = errno;
            close(queue_);
            throw std::system_error(error, std::generic_category(), "Watch target process exit");
        }
    }

    ~ProcessExitWatch() { close(queue_); }
    ProcessExitWatch(const ProcessExitWatch&) = delete;
    ProcessExitWatch& operator=(const ProcessExitWatch&) = delete;

    bool exited() {
        if (exited_) return true;
        struct kevent event;
        const timespec timeout{};
        const int count = kevent(queue_, nullptr, 0, &event, 1, &timeout);
        if (count < 0) {
            if (errno == EINTR) return false;
            throw std::system_error(errno, std::generic_category(), "Read target process exit");
        }
        if (!count) return false;
        if (event.flags & EV_ERROR)
            throw std::system_error(static_cast<int>(event.data), std::generic_category(), "Target process exit event");
        if (!(event.fflags & NOTE_EXIT)) throw std::runtime_error("Unexpected target process event");
        exited_ = true;
        return true;
    }

private:
    int queue_ = -1;
    bool exited_ = false;
};

} // namespace hearlo
