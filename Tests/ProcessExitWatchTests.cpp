#include "ProcessExitWatch.hpp"
#include <chrono>
#include <csignal>
#include <cstdio>
#include <libproc.h>
#include <sys/wait.h>
#include <thread>

namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

class Child {
public:
    Child() {
        int ends[2];
        require(pipe(ends) == 0, "pipe failed");
        pid_ = fork();
        if (pid_ == 0) {
            close(ends[1]);
            char command;
            const auto count = read(ends[0], &command, 1);
            _exit(count == 1 ? 0 : 1);
        }
        close(ends[0]);
        if (pid_ < 0) { close(ends[1]); throw std::runtime_error("fork failed"); }
        command_ = ends[1];
    }
    ~Child() {
        if (!reaped_) { kill(pid_, SIGKILL); waitpid(pid_, nullptr, 0); }
        close(command_);
    }
    pid_t pid() const { return pid_; }
    void finish(bool force = false) {
        if (force) require(kill(pid_, SIGKILL) == 0, "kill failed");
        else require(write(command_, "x", 1) == 1, "child command failed");
        int status;
        require(waitpid(pid_, &status, 0) == pid_, "wait failed");
        reaped_ = true;
        require(force ? WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL :
                WIFEXITED(status) && WEXITSTATUS(status) == 0, "unexpected child exit");
    }
private:
    pid_t pid_;
    int command_;
    bool reaped_ = false;
};

void observed(hearlo::ProcessExitWatch& watch) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!watch.exited() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(watch.exited(), "exit was not observed");
    require(watch.exited(), "consumed exit state was lost");
}

int descriptors() {
    proc_fdinfo entries[512];
    const int size = proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, entries, sizeof(entries));
    require(size > 0 && size < static_cast<int>(sizeof(entries)), "descriptor query failed");
    return size / sizeof(proc_fdinfo);
}
}

int main() {
    try {
        for (bool force : {false, true}) {
            Child child;
            hearlo::ProcessExitWatch watch(child.pid());
            require(!watch.exited(), "live child reported exited");
            child.finish(force);
            observed(watch);
        }
        {
            Child selected, unrelated;
            hearlo::ProcessExitWatch watch(selected.pid());
            unrelated.finish();
            require(!watch.exited(), "unrelated exit selected the target");
            selected.finish();
            observed(watch);
        }
        {
            Child live, dead;
            dead.finish();
            const auto before = descriptors();
            for (int i = 0; i < 100; ++i) {
                hearlo::ProcessExitWatch temporary(live.pid());
                require(!temporary.exited(), "live child changed while recreating watch");
                bool rejected = false;
                try { hearlo::ProcessExitWatch stale(dead.pid()); }
                catch (const std::system_error& error) { rejected = error.code().value() == ESRCH; }
                require(rejected, "reaped PID was accepted");
            }
            require(descriptors() == before, "process-watch descriptor leak");
            live.finish();
        }
        bool invalid = false;
        try { hearlo::ProcessExitWatch watch(0); }
        catch (const std::invalid_argument&) { invalid = true; }
        require(invalid, "zero PID was accepted");
        std::puts("Process exit: normal, killed, unrelated, stale, persistent state and descriptor cleanup passed");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
