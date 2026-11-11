#include "../Shared/ControlHeartbeat.hpp"
#include <array>
#include <csignal>
#include <iostream>
#include <sys/wait.h>

using namespace std::chrono_literals;

static void childCase(unsigned test) {
    alarm(5);
    hearlo::ControlHeartbeat heartbeat;
    if (test == 0) {
        heartbeat.beat();
        std::this_thread::sleep_for(1200ms); // Startup alone must not arm the guard.
    } else {
        heartbeat.arm();
        if (test == 1) std::this_thread::sleep_for(2s); // No supervising heartbeat.
        if (test == 2) for (int i = 0; i < 12; ++i) {
            std::this_thread::sleep_for(100ms);
            heartbeat.beat();
        }
        if (test == 3) {
            std::this_thread::sleep_for(700ms);
            heartbeat.arm(); // Rebuilding a route must not extend a stale lease.
            std::this_thread::sleep_for(700ms);
        }
        if (test == 4) {
            int fd[2];
            if (pipe(fd)) _exit(90);
            // The guard must exit even when diagnostics block the control thread.
            std::array<char, 65536> bytes{};
            while (true) if (write(fd[1], bytes.data(), bytes.size()) < 0) _exit(91);
        }
    }
}

int main() {
    for (unsigned test = 0; test < 5; ++test) {
        const auto start = std::chrono::steady_clock::now();
        const pid_t child = fork();
        if (child < 0) return 1;
        if (!child) { childCase(test); _exit(0); }
        int status = 0;
        if (waitpid(child, &status, 0) != child) return 1;
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        const int expected = test == 0 || test == 2 ? 0 : hearlo::ControlHeartbeat::exitStatus;
        if (!WIFEXITED(status) || WEXITSTATUS(status) != expected || seconds >= 2) {
            std::cerr << "FAIL heartbeat case " << test << " status " << status << " seconds " << seconds << '\n';
            return 1;
        }
        std::cout << "PASS heartbeat case " << test << " seconds " << seconds << '\n';
    }
}
