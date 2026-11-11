#import <Foundation/Foundation.h>
#include "AnalysisWake.hpp"
using hearlo::AnalysisWake;
#include <atomic>
#include <thread>
#include <chrono>
#include <iostream>
#include <memory>

int main(){@autoreleasepool{
    AnalysisWake before;before.notify();before.wait();
    AnalysisWake coalesced;for(int i=0;i<10000;++i)coalesced.notify();coalesced.wait();
    std::atomic<bool> waiting{false},returned{false};
    std::thread blocked([&]{waiting.store(true);coalesced.wait();returned.store(true);});
    while(!waiting.load())std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const bool didBlock=!returned.load();coalesced.notify();blocked.join();
    if(!didBlock)return 1;
    for(int round=0;round<20;++round){
        AnalysisWake wake;std::atomic<unsigned> published{0},consumed{0};std::atomic<bool> stop{false};
        std::thread consumer([&]{for(;;){
            const auto seen=published.load();consumed.store(seen);
            if(stop.load()&&seen==20000)return;
            if(seen==published.load())wake.wait();
        }});
        std::thread notifications([&]{for(int i=0;i<10000;++i)wake.notify();});
        for(unsigned i=1;i<=20000;++i){published.store(i);wake.notify();if(i%7==0)std::this_thread::yield();}
        notifications.join();stop.store(true);wake.notify();consumer.join();
        if(consumed.load()!=20000)return 2;
    }
    for(int i=0;i<100;++i){AnalysisWake wake;std::atomic<bool> stop{false};std::thread consumer([&]{while(!stop.load())wake.wait();});
        stop.store(true);wake.notify();consumer.join();}
    auto timed=std::make_shared<AnalysisWake>();
    if(timed->waitForOneMillisecond())return 3;
    for(int round=0;round<1000;++round){
        std::atomic<bool> published{false};
        std::thread producer([&,held=timed]{std::this_thread::sleep_for(std::chrono::microseconds(round%3*700));
            published.store(true);held->notify();});
        bool notified=false;const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(1);
        while(!notified&&std::chrono::steady_clock::now()<until)notified=timed->waitForOneMillisecond();
        producer.join();
        if(!notified||!published.load()||timed->waitForOneMillisecond())return 4;
    }
    std::weak_ptr<AnalysisWake> weak=timed;std::atomic<bool> release{false};
    std::thread late([held=timed,&release]{while(!release.load())std::this_thread::yield();held->notify();});
    timed.reset();const bool retained=!weak.expired();release.store(true);late.join();
    if(!retained||!weak.expired())return 5;
    std::cout<<"{\"passed\":true,\"pre_signal\":true,\"coalesced_signals\":10000,\"race_rounds\":20,\"publications_per_round\":20000,\"idle_stops\":100,\"timed_notification_races\":1000,\"callback_lifetime\":true}\n";
}}
