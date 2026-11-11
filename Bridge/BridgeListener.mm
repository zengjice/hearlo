#import "BridgeListener.h"
#include <unistd.h>

@implementation HearloBridgeListener {
    HearloBridgeController *_controller;
    NSXPCConnection *_owner;
}
- (instancetype)initWithController:(HearloBridgeController *)controller listener:(NSXPCListener *)listener {
    NSString *requirement = HearloPeerRequirement(@"com.gravtice.hearlo");
    if (!requirement) return nil;
    if ((self = [super init])) {
        _controller = controller;
        [listener setConnectionCodeSigningRequirement:requirement];
        listener.delegate = self;
    }
    return self;
}
- (BOOL)listener:(NSXPCListener *)listener shouldAcceptNewConnection:(NSXPCConnection *)connection {
    (void)listener;
    if (connection.effectiveUserIdentifier != geteuid()) return NO;
    @synchronized (self) {
        if (_owner) return NO;
        _owner = connection;
    }
    connection.exportedInterface = HearloBridgeInterface();
    connection.exportedObject = _controller;
    __weak HearloBridgeListener *weakSelf = self;
    __weak NSXPCConnection *weakConnection = connection;
    void (^disconnected)(void) = ^{
        HearloBridgeListener *strongSelf = weakSelf;
        NSXPCConnection *ended = weakConnection;
        if (!strongSelf || !ended) return;
        @synchronized (strongSelf) {
            if (strongSelf->_owner != ended) return;
            // Queue the pause before a newly attached controller can send start/resume.
            [strongSelf->_controller controllerDisconnected];
            strongSelf->_owner = nil;
        }
        [ended invalidate];
    };
    connection.interruptionHandler = disconnected;
    connection.invalidationHandler = disconnected;
    [connection resume];
    return YES;
}
@end
