#import <Foundation/Foundation.h>
#import <Security/Security.h>
#include "ProcessExclusionCache.hpp"
#define main audioProbeMainForExclusionTests
#include "../Tools/AudioProbe/main.mm"
#undef main
#include <iostream>
#include <poll.h>
#include <stdexcept>

static void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
static std::string line(NSFileHandle* handle) {
    std::string text;
    for (;;) {
        pollfd descriptor{handle.fileDescriptor, POLLIN, 0};
        require(poll(&descriptor,1,5000)>0,"Child readiness timeout");
        char byte;require(read(descriptor.fd,&byte,1)==1,"Child closed pipe unexpectedly");
        if(byte=='\n')return text;
        text.push_back(byte);require(text.size()<4096,"Oversized child reply");
    }
}
struct Child {
    NSTask* task=[NSTask new];
    NSPipe* input=[NSPipe pipe];
    NSPipe* output=[NSPipe pipe];
    explicit Child(NSString* path) {
        task.executableURL=[NSURL fileURLWithPath:path];task.arguments=@[@"--child"];
        task.standardInput=input;task.standardOutput=output;task.standardError=NSFileHandle.fileHandleWithNullDevice;
        NSError* error=nil;require([task launchAndReturnError:&error],"Start child failed");
        require(line(output.fileHandleForReading)=="ready","Child did not start");
    }
    ~Child() { stop(); }
    pid_t pid() const { return task.processIdentifier; }
    void stop() { if(task.running)[task terminate];[task waitUntilExit]; }
    void exec(NSString* path) {
        const pid_t original=pid();
        [input.fileHandleForWriting writeData:[[NSString stringWithFormat:@"exec\n%@\n",path] dataUsingEncoding:NSUTF8StringEncoding]];
        require(line(output.fileHandleForReading)=="ready" && pid()==original,"exec did not keep the PID");
    }
};
static unsigned lookupCount=0;
static NSString* lookup(pid_t pid) { ++lookupCount;return processExecutable(pid); }
struct Fixture {
    NSString* root;
    NSString* selected;
    NSString* outside;
    NSString* self;
    Fixture(NSString* executable) : self([NSURL fileURLWithPath:executable].URLByResolvingSymlinksInPath.path) {
        root=[NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString]].URLByResolvingSymlinksInPath.path;
        selected=[root stringByAppendingPathComponent:@"Selected.app/Contents/MacOS/worker"];
        outside=[root stringByAppendingPathComponent:@"Outside.app/Contents/MacOS/worker"];
        for(NSString* path in @[selected,outside]) {
            auto* parent=path.stringByDeletingLastPathComponent;
            require([NSFileManager.defaultManager createDirectoryAtPath:parent withIntermediateDirectories:YES attributes:nil error:nil],"Create fixture directory");
            require([NSFileManager.defaultManager copyItemAtPath:self toPath:path error:nil],"Copy executable");
            NSDictionary* info=@{@"CFBundleIdentifier":[@"com.gravtice.hearlo.cache." stringByAppendingString:parent.stringByDeletingLastPathComponent.stringByDeletingLastPathComponent.lastPathComponent],
                @"CFBundleExecutable":@"worker",@"CFBundlePackageType":@"APPL"};
            require([info writeToFile:[parent.stringByDeletingLastPathComponent stringByAppendingPathComponent:@"Info.plist"] atomically:YES],"Write fixture metadata");
        }
    }
    ~Fixture() { [NSFileManager.defaultManager removeItemAtPath:root error:nil]; }
    NSString* prefix() const { return [[root stringByAppendingPathComponent:@"Selected.app/Contents"] stringByAppendingString:@"/"]; }
    NSString* copy(NSString* relative) {
        auto* path=[root stringByAppendingPathComponent:relative];
        require([NSFileManager.defaultManager createDirectoryAtPath:path.stringByDeletingLastPathComponent withIntermediateDirectories:YES attributes:nil error:nil],"Create copy directory");
        require([NSFileManager.defaultManager copyItemAtPath:self toPath:path error:nil],"Copy executable");return path;
    }
};
static bool query(hearlo::ProcessExclusionCache& cache,uint32_t object,pid_t pid,NSString* prefix) {
    cache.beginPoll(prefix.fileSystemRepresentation,{object});
    if(cache.excludes(object,pid))return false;
    auto watch=cache.watch(pid);
    NSString* path=lookup(pid);
    if(!path)return false;
    if([path hasPrefix:prefix])return true;
    cache.remember(object,pid,path.fileSystemRepresentation,std::move(watch),[&]{return [lookup(pid) isEqualToString:path];});
    return false;
}
static unsigned fdCount() { unsigned n=0;for(int fd=0;fd<4096;++fd)if(fcntl(fd,F_GETFD)>=0)++n;return n; }
static void passed(const char* name) { std::cout<<"PASS "<<name<<std::endl; }

int main(int argc,const char* argv[]) {
    if(argc==2 && std::string(argv[1])=="--child") {
        std::cout<<"ready"<<std::endl;
        std::string command,path;
        while(std::getline(std::cin,command)) {
            if(command!="exec" || !std::getline(std::cin,path))return 2;
            execl(path.c_str(),path.c_str(),"--child",nullptr);return 3;
        }
        return 0;
    }
    @autoreleasepool {
        try {
            Fixture f(@(argv[0]));
            using Cache=hearlo::ProcessExclusionCache;
            {
                Child c(f.outside);Cache cache;lookupCount=0;
                require(!query(cache,1,c.pid(),f.prefix()) && lookupCount==2 && cache.size()==1,"Cold exclusion must be revalidated");
                require(!query(cache,1,c.pid(),f.prefix()) && lookupCount==2,"Stable outside process should use cached exclusion");
                passed("stable_outside_is_cached");
                c.exec(f.selected);
                require(query(cache,1,c.pid(),f.prefix()) && lookupCount==3 && cache.size()==0,"exec into selected app must invalidate");
                require(query(cache,1,c.pid(),f.prefix()) && lookupCount==4,"Members must stay uncached");
                passed("same_pid_exec_into_selected_app_and_uncached_members");
                c.exec(f.outside);
                require(!query(cache,1,c.pid(),f.prefix()) && cache.size()==1,"exec outside must not remain selected");
                passed("same_pid_exec_outside");
                c.stop();require(!cache.excludes(1,c.pid()) && cache.size()==0,"Exit invalidation");
                passed("process_exit");
            }
            {
                Child a(f.outside),b(f.outside);Cache cache;
                require(!query(cache,1,a.pid(),f.prefix()),"Initial exclusion");lookupCount=0;
                require(!query(cache,1,b.pid(),f.prefix()) && lookupCount==2,"A changed PID must be re-queried");
                passed("same_audio_object_new_pid");lookupCount=0;
                require(!query(cache,2,b.pid(),f.prefix()) && lookupCount==2 && cache.size()==1,"Changed audio object must replace old entry");
                passed("new_audio_object_prunes_previous");
                auto* prefix=[f.outside.stringByDeletingLastPathComponent stringByAppendingString:@"/"];lookupCount=0;
                require(query(cache,2,b.pid(),prefix) && lookupCount==1 && cache.size()==0,"Target scope changes must drop exclusions");
                passed("target_scope_change");
            }
            for(NSString* mode in @[@"file_move",@"directory_move",@"replacement",@"metadata",@"deletion"]) {
                auto* path=f.copy([NSString stringWithFormat:@"%@/worker",mode]);Child c(path);Cache cache;
                require(!query(cache,1,c.pid(),f.prefix()) && cache.size()==1,"Prepare changed-path exclusion");
                if([mode isEqualToString:@"metadata"]) require(chmod(path.fileSystemRepresentation,0711)==0,"Change mode");
                else if([mode isEqualToString:@"deletion"]) require(unlink(path.fileSystemRepresentation)==0,"Remove owned executable");
                else if([mode isEqualToString:@"directory_move"]) {
                    auto* target=[f.selected.stringByDeletingLastPathComponent stringByAppendingPathComponent:@"moved-directory"];
                    require(rename(path.stringByDeletingLastPathComponent.fileSystemRepresentation,target.fileSystemRepresentation)==0,"Move parent directory");
                } else {
                    auto* target=[f.selected.stringByDeletingLastPathComponent stringByAppendingPathComponent:mode];
                    require(rename(path.fileSystemRepresentation,target.fileSystemRepresentation)==0,"Move executable");
                    if([mode isEqualToString:@"replacement"])require([NSFileManager.defaultManager copyItemAtPath:f.self toPath:path error:nil],"Replace old path");
                }
                lookupCount=0;bool selected=query(cache,1,c.pid(),f.prefix());
                require(lookupCount>0,"File changes must invalidate before querying");
                require(selected==[processExecutable(c.pid()) hasPrefix:f.prefix()],"Changed-path result differs from original resolver");
                passed(mode.UTF8String);
            }
            {
                Child c(f.outside);Cache cache;auto watch=cache.watch(c.pid());c.exec(f.selected);
                cache.remember(1,c.pid(),f.outside.fileSystemRepresentation,std::move(watch),[]{return true;});
                require(cache.size()==0,"exec during preparation must reject caching");passed("exec_during_cache_preparation");
                cache.remember(1,c.pid(),f.selected.fileSystemRepresentation,cache.watch(c.pid()),[]{return false;});
                require(cache.size()==0,"Failed second lookup cannot be cached");passed("failed_path_revalidation");
                require(!cache.watch(-1),"Invalid process cannot be watched");passed("unavailable_watch");
                cache.remember(1,c.pid(),"/missing/hearlo-cache-test",cache.watch(c.pid()),[]{return true;});
                require(cache.size()==0,"Missing file must not be cached");passed("failed_file_lookup");
            }
            {
                const auto before=fdCount();
                std::vector<int> prior;for(int fd=0;fd<4096;++fd)if(fcntl(fd,F_GETFD)>=0)prior.push_back(fd);
                {
                    Cache cache;std::vector<uint32_t> objects;for(unsigned i=0;i<Cache::capacity;++i)objects.push_back(i+1);
                    cache.beginPoll("scope",objects);
                    for(auto id:objects)cache.remember(id,getpid(),f.self.fileSystemRepresentation,cache.watch(getpid()),[]{return true;});
                    require(cache.size()==Cache::capacity && !cache.watch(getpid()),"Cache capacity must be bounded");
                    require(fdCount()==before+Cache::capacity,"Each cache entry owns exactly one descriptor");
                    for(int fd=0;fd<4096;++fd) {
                        const auto flags=fcntl(fd,F_GETFD);
                        if(flags>=0 && std::find(prior.begin(),prior.end(),fd)==prior.end())require(flags & FD_CLOEXEC,"Watch descriptors must close on exec");
                    }
                    cache.beginPoll("scope",{});require(cache.size()==0 && fdCount()==before,"Prune must close descriptors");
                    cache.beginPoll("scope",{1});cache.remember(1,getpid(),f.self.fileSystemRepresentation,cache.watch(getpid()),[]{return true;});
                }
                require(fdCount()==before,"Destruction must close the remaining descriptor");passed("capacity_prune_and_destruction");
            }
            return 0;
        } catch(const std::exception& e) { std::cerr<<"FAIL "<<e.what()<<std::endl;return 1; }
    }
}
