#pragma once
#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hearlo {
// Keep the descriptor open for the full route lifetime, including teardown.
class RouteLock {
public:
    explicit RouteLock(const char *path) {
        descriptor_ = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        if (descriptor_ < 0) throw std::system_error(errno, std::generic_category(), "Open route ownership lock");
        struct stat info{};
        if (fstat(descriptor_, &info) != 0 || !S_ISREG(info.st_mode) || info.st_uid != geteuid()) {
            close(descriptor_);
            throw std::runtime_error("Route ownership lock must be an owned regular file");
        }
        if (flock(descriptor_, LOCK_EX | LOCK_NB) != 0) {
            const int error = errno;
            close(descriptor_);
            throw std::system_error(error, std::generic_category(), "Another audio worker owns this route");
        }
    }
    ~RouteLock() { close(descriptor_); }
    RouteLock(const RouteLock&) = delete;
    RouteLock& operator=(const RouteLock&) = delete;
private:
    int descriptor_ = -1;
};
}
