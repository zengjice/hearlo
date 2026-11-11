#import "BridgeXPCSupport.h"

NSXPCInterface *HearloTestEndpointInterface(void) {
    return [NSXPCInterface interfaceWithProtocol:@protocol(HearloTestEndpointProtocol)];
}

NSXPCListenerEndpoint *HearloTestEndpoint(void) {
    NSXPCConnection *connection = [[NSXPCConnection alloc] initWithServiceName:@"com.gravtice.hearlo.bridge"];
    connection.remoteObjectInterface = HearloTestEndpointInterface();
    [connection resume];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSXPCListenerEndpoint *endpoint = nil;
    id<HearloTestEndpointProtocol> proxy = [connection remoteObjectProxyWithErrorHandler:^(NSError *) {
        dispatch_semaphore_signal(done);
    }];
    [proxy readEndpointWithReply:^(NSXPCListenerEndpoint *value) { endpoint = value; dispatch_semaphore_signal(done); }];
    // launchd can throttle the embedded test service after deliberate SIGKILL.
    // This rendezvous precedes BridgeClient; its product timeout remains 3 seconds.
    const auto status = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 12000000000));
    [connection invalidate];
    return status == 0 ? endpoint : nil;
}
