#pragma once
#include <algorithm>
#include <cstdint>
#include <fcntl.h>
#include <map>
#include <memory>
#include <string>
#include <sys/event.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace hearlo {

// Single discovery queue only. Cache exclusions, never permission to capture a process.
class ProcessExclusionCache {
public:
    static constexpr size_t capacity = 64;
    class Watch {
    public:
        explicit Watch(pid_t pid) {
            if (pid <= 0) return;
            fd_ = kqueue();
            if (fd_ < 0) return;
            struct kevent event;
            EV_SET(&event, pid, EVFILT_PROC, EV_ADD | EV_CLEAR, NOTE_EXIT | NOTE_EXEC, 0, nullptr);
            if (fcntl(fd_, F_SETFD, FD_CLOEXEC) < 0 || kevent(fd_, &event, 1, nullptr, 0, nullptr) < 0) {
                close(fd_); fd_ = -1;
            }
        }
        ~Watch() { if (fd_ >= 0) close(fd_); }
        Watch(const Watch&) = delete;
        Watch& operator=(const Watch&) = delete;
        bool unchanged() noexcept {
            if (fd_ < 0 || invalid_) return false;
            struct kevent event;
            const timespec timeout{};
            invalid_ = kevent(fd_, nullptr, 0, &event, 1, &timeout) != 0;
            return !invalid_;
        }
    private:
        int fd_ = -1;
        bool invalid_ = false;
    };

    void beginPoll(const char* scope, const std::vector<uint32_t>& objects) {
        if (scope_ != scope) { entries_.clear(); scope_ = scope; }
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (std::find(objects.begin(), objects.end(), it->first) == objects.end()) it = entries_.erase(it);
            else ++it;
        }
    }
    bool excludes(uint32_t object, pid_t pid) {
        auto it = entries_.find(object);
        if (it == entries_.end()) return false;
        const auto& entry = it->second;
        struct stat current{};
        if (entry.pid == pid && entry.watch->unchanged() && stat(entry.path.c_str(), &current) == 0 &&
            sameFile(entry.file, current) && entry.watch->unchanged()) return true;
        entries_.erase(it);
        return false;
    }
    std::unique_ptr<Watch> watch(pid_t pid) const {
        if (entries_.size() >= capacity) return nullptr;
        auto result = std::make_unique<Watch>(pid);
        return result->unchanged() ? std::move(result) : nullptr;
    }
    template<class Validate>
    void remember(uint32_t object, pid_t pid, const char* path, std::unique_ptr<Watch> watch, Validate validate) {
        struct stat before{}, after{};
        if (!watch || entries_.size() >= capacity || !watch->unchanged() || stat(path, &before) != 0 ||
            !S_ISREG(before.st_mode) || !validate() || stat(path, &after) != 0 || !sameFile(before, after) ||
            !watch->unchanged()) return;
        entries_.insert_or_assign(object, Entry{pid, path, after, std::move(watch)});
    }
    size_t size() const noexcept { return entries_.size(); }

private:
    static bool sameFile(const struct stat& a, const struct stat& b) noexcept {
        return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
            a.st_mtimespec.tv_sec == b.st_mtimespec.tv_sec && a.st_mtimespec.tv_nsec == b.st_mtimespec.tv_nsec &&
            a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
    }
    struct Entry {
        pid_t pid;
        std::string path;
        struct stat file;
        std::unique_ptr<Watch> watch;
    };
    std::string scope_;
    std::map<uint32_t, Entry> entries_;
};

} // namespace hearlo
