#import "BridgeController.h"
#import <Foundation/Foundation.h>
#include <chrono>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
void require(bool v,const char* text) { if(!v) throw std::runtime_error(text); }
NSString* action(void (^block)(void (^)(NSString*))) {
    auto done=dispatch_semaphore_create(0);__block NSString* error=nil;
    block(^(NSString* value){error=value;dispatch_semaphore_signal(done);});
    require(dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,3000000000))==0,"Action timeout");return error;
}
NSDictionary* state(HearloBridgeController* c) {
    auto done=dispatch_semaphore_create(0);__block NSData* data=nil;
    [c readStateWithReply:^(NSData* value){data=value;dispatch_semaphore_signal(done);}];
    require(dispatch_semaphore_wait(done,dispatch_time(DISPATCH_TIME_NOW,1000000000))==0,"State timeout");
    return [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
}
NSDictionary* wait(HearloBridgeController* c,const std::function<bool(NSDictionary*)>& predicate) {
    const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(std::chrono::steady_clock::now()<end) {
        auto s=state(c);if(predicate(s)) return s;
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    throw std::runtime_error("Controller state did not settle");
}
}

int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            require(argc==3,"Expected owned fake-worker and fixture app");
            auto c=[[HearloBridgeController alloc] initWithWorkerURL:[NSURL fileURLWithPath:@(argv[1])]];
            require(action(^(void (^reply)(NSString*)){[c startApplication:@(argv[2]) outputUID:@"fixture" processingEnabled:YES strength:@"gentle" reply:reply];})!=nil,
                    "Unverified gentle processing was accepted");
            require([state(c)[@"worker_pid"] intValue]==0,"Rejected configuration started a worker");
            require(!action(^(void (^reply)(NSString*)){[c startApplication:@(argv[2]) outputUID:@"fixture" processingEnabled:NO strength:@"gentle" reply:reply];}),
                    "Gentle preference must remain usable in original-audio routing");
            wait(c,[](NSDictionary* s){return [s[@"phase"] isEqual:@"running"];});
            require(action(^(void (^reply)(NSString*)){[c setProcessingEnabled:YES reply:reply];})!=nil,"Resume accepted unverified gentle");
            require(![state(c)[@"processing_requested"] boolValue],"Rejected resume enabled processing");
            require(!action(^(void (^reply)(NSString*)){[c setProcessingStrength:@"strong" reply:reply];}),"Explicit strong selection failed");
            wait(c,[](NSDictionary* s){return [s[@"processing_requested"] boolValue] && [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"ready"];});
            require(action(^(void (^reply)(NSString*)){[c setProcessingStrength:@"gentle" reply:reply];})!=nil,"Unverified mode switch was accepted");
            wait(c,[](NSDictionary* s){return ![s[@"processing_requested"] boolValue] && [s[@"probe"][@"analysis"][@"detector"][@"state"] isEqual:@"disabled"];});
            require(!action(^(void (^reply)(NSString*)){[c setProcessingEnabled:YES reply:reply];}),"Strong resume failed");
            require(!action(^(void (^reply)(NSString*)){[c setProcessingEnabled:NO reply:reply];}),"Pause failed");
            require(!action(^(void (^reply)(NSString*)){[c stopWithReply:reply];}),"Stop failed");
            require([state(c)[@"worker_pid"] intValue]==0,"Stop left a worker running");
            std::cout<<"PASS raw10 Bridge config,explicit strong,bypass,gentle rejection/pause,resume,stop\n";
        } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
    }
}
