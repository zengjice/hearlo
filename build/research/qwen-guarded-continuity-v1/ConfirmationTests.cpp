#include "QwenConfirmation.hpp"
#include <cassert>
#include <iostream>
int main() {
    hearlo::QwenConfirmation policy;
    const double threshold=policy.acceptancePoint;
    const std::array<double,3> high{.1,.1,.1},low{0,0,0},pair{.1,.1,0};
    assert(policy.observe(2,low,high)<threshold); // New head cannot enter.
    assert(policy.observe(3,pair,high)<threshold); // Original guard remains necessary.
    assert(policy.observe(4,high,low)>=threshold);
    assert(policy.observe(6,low,pair)>=threshold); // Exact adjacency can continue.
    assert(policy.observe(8,pair,low)>=threshold); // Existing continuation is retained.
    assert(policy.observe(11,low,high)<threshold); // Gap re-arms original entry.
    policy.reset();
    assert(policy.observe(2,low,high)<threshold);
    // Exhaustively exercise all six per-cell classifications, then a second query.
    for(int first=0;first<64;++first) for(int second=0;second<64;++second) {
        policy.reset();
        auto probabilities=[](int bits,int offset) {
            return std::array<double,3>{(bits&(1<<offset))?.1:0,(bits&(2<<offset))?.1:0,(bits&(4<<offset))?.1:0};
        };
        const bool entry=(first&7)==7;
        assert((policy.observe(2,probabilities(first,0),probabilities(first,3))>=threshold)==entry);
        const bool expected=(second&7)==7 || (entry&&((second&3)==3 || (second&24)==24));
        assert((policy.observe(4,probabilities(second,0),probabilities(second,3))>=threshold)==expected);
    }
    std::cout<<"Entry, adjacency, gap, reset, and 4096 two-step policy pairs passed\n";
}
