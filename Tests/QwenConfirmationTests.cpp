#include "Qwen/QwenConfirmation.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

int main(int argc, char** argv) {
    try {
        hearlo::QwenConfirmation policy;
        const double threshold = hearlo::QwenConfirmation::acceptancePoint;
        auto accepted = [&](int64_t cell, std::array<double, 3> scores) {
            return policy.observe(cell, scores, {0,0,0}) >= threshold;
        };
        require(!accepted(2, {1,1,0}), "A positive pair cannot start an isolated sound");
        require(accepted(3, {threshold,threshold,threshold}), "Strict entry retains the exact threshold");
        require(accepted(4, {1,1,0}), "An overlapping pair can continue without the guard");
        require(accepted(6, {1,1,0}), "A touching pair is continuous");
        require(!accepted(7, {0,1,1}), "Continuation still requires the first target cell");
        require(!accepted(8, {1,0,1}), "Continuation still requires the second target cell");
        require(!accepted(9, {1,1,0}), "A gap needs a new strict entry");
        require(accepted(10, {1,1,1}), "Strict entry works after a gap");
        policy.reset();
        require(!accepted(2, {1,1,0}), "Reset clears prior stream confirmation");
        require(policy.observe(3,{0,0,0},{1,1,1})<threshold,"Continuation head cannot start a sound");
        require(policy.observe(4,{1,1,1},{0,0,0})>=threshold,"Original head can enter independently");
        require(policy.observe(6,{0,0,0},{1,1,0})>=threshold,"New pair sustains an adjacent sound");
        require(policy.observe(9,{0,0,0},{1,1,1})<threshold,"A real gap re-arms original entry");
        for (int first=0;first<64;++first) for (int second=0;second<64;++second) {
            policy.reset();
            auto probabilities=[](int bits,int offset) {
                return std::array<double,3>{(bits&(1<<offset))?1.:0.,(bits&(2<<offset))?1.:0.,(bits&(4<<offset))?1.:0.};
            };
            const bool entry=(first&7)==7;
            require((policy.observe(2,probabilities(first,0),probabilities(first,3))>=threshold)==entry,"Only original strict entry");
            const bool expected=(second&7)==7 || (entry&&((second&3)==3 || (second&24)==24));
            require((policy.observe(4,probabilities(second,0),probabilities(second,3))>=threshold)==expected,"Either adjacent pair continues");
        }
        policy.reset();
        if (argc == 2) {
            std::ifstream file(argv[1]); require(bool(file), "Missing cached score fixture");
            std::string line, lastStream; size_t count = 0;
            while (std::getline(file, line)) {
                std::replace(line.begin(), line.end(), ',', ' ');
                std::istringstream fields(line); std::string stream; int64_t cell; int expected;
                std::array<double,3> scores{};
                require(bool(fields >> stream >> cell >> scores[0] >> scores[1] >> scores[2] >> expected), "Invalid cached score row");
                if (stream != lastStream) { policy.reset(); lastStream = stream; }
                require(accepted(cell,scores) == bool(expected), "Native policy differs from the audition rule");
                ++count;
            }
            require(count > 0, "Empty parity fixture");
            std::cout << "PASS cached_score_parity rows=" << count << '\n';
        }
        std::cout << "PASS strict_entry_continuation_gap_and_reset\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
