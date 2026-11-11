#import "BridgeListener.h"
#import "BridgeXPCSupport.h"
#include <csignal>
#include <unistd.h>

@interface EndpointBootstrap : NSObject <NSXPCListenerDelegate, HearloTestEndpointProtocol>
@property(strong) NSXPCListenerEndpoint *endpoint;
@end
@implementation EndpointBootstrap
- (void)readEndpointWithReply:(void (^)(NSXPCListenerEndpoint *))reply { reply(self.endpoint); }
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)connection {
    (void)listener;
    connection.exportedInterface = HearloTestEndpointInterface();
    connection.exportedObject = self;
    [connection resume];
    return YES;
}
@end

// Ephemeral test service: the production listener/controller, a simulated worker,
// and no settings restoration, Core Audio, login item, or permission request.
int main() {
    @autoreleasepool {
        signal(SIGPIPE, SIG_IGN);
        NSDictionary *fixture = [NSJSONSerialization JSONObjectWithData:
            [NSData dataWithContentsOfFile:[NSBundle.mainBundle pathForResource:@"fixture" ofType:@"json"]]
            options:0 error:nil];
        NSString *directory = fixture[@"directory"];
        NSString *worker = fixture[@"worker"];
        if (!directory || !worker) return 2;
        NSString *log = [directory stringByAppendingPathComponent:@"services.jsonl"];
        FILE *file = fopen(log.fileSystemRepresentation, "a");
        if (!file) return 3;
        fprintf(file, "{\"pid\":%d}\n", getpid());
        fclose(file);
        [NSProcessInfo.processInfo disableAutomaticTermination:@"Bounded IPC test"];
        static HearloBridgeController *controller = [[HearloBridgeController alloc]
            initWithWorkerURL:[NSURL fileURLWithPath:worker]];
        static NSXPCListener *listener = NSXPCListener.anonymousListener;
        static HearloBridgeListener *delegate = [[HearloBridgeListener alloc] initWithController:controller listener:listener];
        if (!delegate) return 4;
        [listener resume];
        // Only the test rendezvous is public; audio control remains behind the
        // same listener-level signature requirement as the production Mach service.
        static EndpointBootstrap *bootstrap = [EndpointBootstrap new];
        bootstrap.endpoint = listener.endpoint;
        NSXPCListener *service = NSXPCListener.serviceListener;
        service.delegate = bootstrap;
        [service resume];
    }
    return 0;
}
