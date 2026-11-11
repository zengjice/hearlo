#import "BridgeListener.h"
#include <csignal>
#include <mach-o/dyld.h>
#include <unistd.h>
#include <vector>


int main() {
    @autoreleasepool {
        signal(SIGPIPE, SIG_IGN);
        uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> path(size);
        if (_NSGetExecutablePath(path.data(), &size) != 0) return 1;
        NSURL *executable = [NSURL fileURLWithPath:@(path.data())].URLByResolvingSymlinksInPath;
        NSURL *contents = executable.URLByDeletingLastPathComponent.URLByDeletingLastPathComponent;
        NSURL *worker = [contents URLByAppendingPathComponent:@"Helpers/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe"];
        if (![NSFileManager.defaultManager isExecutableFileAtPath:worker.path]) return 1;
        NSURL *settingsDirectory = [[NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory
            inDomains:NSUserDomainMask].firstObject URLByAppendingPathComponent:@"Hearlo" isDirectory:YES];
        [NSFileManager.defaultManager createDirectoryAtURL:settingsDirectory withIntermediateDirectories:YES
            attributes:@{NSFilePosixPermissions:@0700} error:nil];
        NSURL *routeURL = [settingsDirectory URLByAppendingPathComponent:@"route.json"];
        NSFileHandle *routeFile = [NSFileHandle fileHandleForReadingFromURL:routeURL error:nil];
        NSData *routeData = [routeFile readDataUpToLength:8193 error:nil];
        [routeFile closeFile];
        if (!routeData && [NSFileManager.defaultManager fileExistsAtPath:routeURL.path]) routeData = NSData.data;
        static HearloBridgeController *controller = [[HearloBridgeController alloc] initWithWorkerURL:worker
            routeLockURL:[settingsDirectory URLByAppendingPathComponent:@"route.lock"]];
        static NSXPCListener *listener = [[NSXPCListener alloc] initWithMachServiceName:@"com.gravtice.hearlo.bridge"];
        static HearloBridgeListener *delegate = [[HearloBridgeListener alloc] initWithController:controller listener:listener];
        if (!delegate) return 1;
        [controller restoreRouteData:routeData];
        [listener resume];
        signal(SIGTERM, SIG_IGN);
        dispatch_source_t termination = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGTERM, 0, dispatch_get_main_queue());
        dispatch_source_set_event_handler(termination, ^{
            [controller stopWithReply:^(NSString *) { _exit(0); }];
        });
        dispatch_resume(termination);
        [NSRunLoop.currentRunLoop run];
    }
    return 0;
}
