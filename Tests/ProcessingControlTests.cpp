#include "ProcessingControl.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
void require(bool value, const char* message) {
    if (!value) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
}

int main() {
    using hearlo::ProcessingCommand;
    hearlo::ProcessingControl initiallyPaused(false);
    require(hearlo::ProcessingControl::revision(initiallyPaused.value()) == 1 && !hearlo::ProcessingControl::enabled(initiallyPaused.value()), "A supervised worker can begin paused without first enabling the detector");
    initiallyPaused.request(true);
    require(hearlo::ProcessingControl::revision(initiallyPaused.value()) == 2 && hearlo::ProcessingControl::enabled(initiallyPaused.value()), "First explicit enable advances the initially paused configuration");
    hearlo::ProcessingControl control;
    require(hearlo::ProcessingControl::revision(control.value()) == 1 && hearlo::ProcessingControl::enabled(control.value()), "Initial processing request has revision one");
    control.request(false);
    require(hearlo::ProcessingControl::revision(control.value()) == 2 && !hearlo::ProcessingControl::enabled(control.value()), "Pause revokes the previous revision");
    control.request(true);
    control.request(true);
    require(hearlo::ProcessingControl::revision(control.value()) == 4 && hearlo::ProcessingControl::enabled(control.value()), "Explicit retry has a new revision even when already requested on");
    control.request(true, hearlo::ProcessingStrength::gentle);
    require(hearlo::ProcessingControl::revision(control.value()) == 5 &&
            hearlo::ProcessingControl::strength(control.value()) == hearlo::ProcessingStrength::gentle,
            "Changing depth atomically advances the active configuration");
    control.request(false);
    require(!hearlo::ProcessingControl::enabled(control.value()) &&
            hearlo::ProcessingControl::strength(control.value()) == hearlo::ProcessingStrength::gentle,
            "Pause retains the last depth without enabling processing");
    control.request(true);
    require(hearlo::ProcessingControl::revision(control.value()) == 7 &&
            hearlo::ProcessingControl::strength(control.value()) == hearlo::ProcessingStrength::gentle,
            "Retry resumes the selected depth with a fresh revision");
    control.requestModel(true);
    require(hearlo::ProcessingControl::qwen(control.value()) && hearlo::ProcessingControl::revision(control.value())==8,
            "Model switch revokes previous commands atomically");
    control.request(false);
    require(hearlo::ProcessingControl::qwen(control.value()) && !hearlo::ProcessingControl::enabled(control.value()),
            "Pause retains model without processing");
    control.requestModel(false);
    require(!hearlo::ProcessingControl::qwen(control.value()) && !hearlo::ProcessingControl::enabled(control.value()),
            "Switching a paused model stays paused");
    const auto previousRevision=hearlo::ProcessingControl::revision(control.value());
    control.request(true,hearlo::ProcessingStrength::mute);
    require(hearlo::processingGain(hearlo::ProcessingControl::strength(control.value()))==0 &&
            hearlo::ProcessingControl::revision(control.value())==previousRevision+1,
            "Mute selects exact zero with a fresh revision");
    control.requestModel(true);control.request(false);control.request(true);
    require(hearlo::ProcessingControl::qwen(control.value()) && hearlo::ProcessingControl::enabled(control.value()) &&
            hearlo::ProcessingControl::strength(control.value())==hearlo::ProcessingStrength::mute,
            "Model switches and pause/resume preserve mute independently");
    control.request(true,hearlo::ProcessingStrength::gentle);
    require(hearlo::ProcessingControl::strength(control.value())==hearlo::ProcessingStrength::gentle &&
            hearlo::ProcessingControl::qwen(control.value()),"Leaving mute clears only its strength flag");
    int descriptors[2];
    require(pipe(descriptors) == 0, "Create owned control pipe");
    const auto flags = fcntl(descriptors[0], F_GETFL);
    std::vector<ProcessingCommand> commands;
    auto consume = [&](ProcessingCommand command) { commands.push_back(command); };
    {
        hearlo::ProcessingControlInput input(descriptors[0]);
        input.poll(consume);
        require(commands.empty(), "An empty open pipe never blocks or invents a request");
        require(write(descriptors[1], "pau", 3) == 3, "Write partial command");
        input.poll(consume);
        require(commands.empty(), "A partial command is not applied");
        require(write(descriptors[1], "se\nresume\npause\n", 16) == 16, "Write remaining and coalesced commands");
        input.poll(consume);
        require(commands == std::vector<ProcessingCommand>{ProcessingCommand::pause, ProcessingCommand::resume, ProcessingCommand::pause},
                "Fragmented and coalesced requests preserve their order");
        require(write(descriptors[1], "gentle\nstrong\n", 14) == 14, "Write both explicit strength requests");
        input.poll(consume);
        require(commands.size() == 5 && commands[3] == ProcessingCommand::gentle && commands[4] == ProcessingCommand::strong,
                "Depth commands preserve their order before controller loss");
        require(write(descriptors[1], "qwen\nlight\n", 11) == 11, "Write both model choices");
        input.poll(consume);
        require(commands.size()==7 && commands[5]==ProcessingCommand::qwen && commands[6]==ProcessingCommand::light,
                "Model commands preserve their order");
        require(write(descriptors[1],"sample\nmark\nfinish\n",19)==19,"Write explicit sampling commands");
        input.poll(consume);
        require(commands.size()==10 && commands[7]==ProcessingCommand::sample && commands[8]==ProcessingCommand::mark && commands[9]==ProcessingCommand::finish,
                "Sample and finish remain distinct from model or gain commands");
        require(write(descriptors[1],"mute\n",5)==5,"Write mute without an extra byte");
        input.poll(consume);
        require(commands.size()==11 && commands.back()==ProcessingCommand::mute,"Mute reaches the bounded control parser");
        close(descriptors[1]);
        input.poll(consume);
        input.poll(consume);
        require(commands.size() == 12 && commands.back() == ProcessingCommand::disconnected,
                "Controller EOF is delivered exactly once so the host can pause");
    }
    require(fcntl(descriptors[0], F_GETFL) == flags, "Original input flags are restored");
    close(descriptors[0]);
    require(pipe(descriptors) == 0, "Create heartbeat protocol pipe");
    {
        hearlo::ControlHeartbeat heartbeat;
        hearlo::ProcessingControlInput input(descriptors[0], &heartbeat);
        const auto count = commands.size();
        require(write(descriptors[1], "pi", 2) == 2, "Write partial heartbeat");
        input.poll(consume);
        require(write(descriptors[1], "ng\nping\npause\n", 14) == 14, "Write heartbeat and command");
        input.poll(consume);
        require(commands.size() == count+1 && commands.back() == ProcessingCommand::pause,
                "Heartbeats never become processing revisions");
    }
    close(descriptors[0]); close(descriptors[1]);
    for (const char* invalid : {"enable\n", "resume!\n", "\n"}) {
        require(pipe(descriptors) == 0, "Create malformed-command pipe");
        {
            hearlo::ProcessingControlInput input(descriptors[0]);
            const std::string_view text(invalid);
            require(write(descriptors[1], text.data(), text.size()) == static_cast<ssize_t>(text.size()), "Write malformed command");
            bool rejected = false;
            try { input.poll(consume); } catch (const std::runtime_error&) { rejected = true; }
            require(rejected, "Unknown and oversized commands fail explicitly");
        }
        close(descriptors[0]); close(descriptors[1]);
    }
    std::cout << "PASS: processing revisions, bounded pipe commands, partial reads and controller loss\n";
}
