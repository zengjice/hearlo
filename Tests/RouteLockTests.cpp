#include "RouteLock.hpp"
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <sys/wait.h>

void require(bool value, const char *message) {
    if (!value) { std::cerr << message << '\n'; std::exit(1); }
}

int main() {
    char directory[] = "/tmp/hearlo-route-lock-XXXXXX";
    require(mkdtemp(directory), "Create test directory");
    const std::string path = std::string(directory) + "/route.lock";
    int channel[2];
    require(pipe(channel) == 0, "Create child handshake");
    const pid_t child = fork();
    require(child >= 0, "Fork lock holder");
    if (!child) {
        close(channel[0]);
        hearlo::RouteLock lock(path.c_str());
        const char ready = 1;
        if (write(channel[1], &ready, 1) != 1) _exit(2);
        pause();
        _exit(3);
    }
    close(channel[1]);
    char ready = 0;
    require(read(channel[0], &ready, 1) == 1 && ready == 1, "Child acquired lock");
    close(channel[0]);
    bool rejected = false;
    try { hearlo::RouteLock duplicate(path.c_str()); }
    catch (const std::system_error& error) { rejected = error.code().value() == EWOULDBLOCK; }
    require(rejected, "Two workers must not own the same route");
    require(kill(child, SIGKILL) == 0, "Kill owned holder");
    int status = 0;
    require(waitpid(child, &status, 0) == child && WIFSIGNALED(status), "Holder exited");
    { hearlo::RouteLock recovered(path.c_str()); }
    const std::string link = std::string(directory) + "/link";
    require(symlink(path.c_str(), link.c_str()) == 0, "Create test symlink");
    rejected = false;
    try { hearlo::RouteLock invalid(link.c_str()); } catch (...) { rejected = true; }
    require(rejected, "Lock does not follow a symlink");
    unlink(link.c_str()); unlink(path.c_str()); rmdir(directory);
}
