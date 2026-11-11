#import "BridgeProtocol.h"

NS_ASSUME_NONNULL_BEGIN

// A single private serial queue owns subprocesses, health and control state.
// The UI may disconnect; playback supervision remains here in the LaunchAgent.
@interface HearloBridgeController : NSObject <HearloBridgeProtocol>
- (instancetype)initWithWorkerURL:(NSURL *)workerURL;
- (instancetype)initWithWorkerURL:(NSURL *)workerURL routeLockURL:(nullable NSURL *)lockURL;
- (void)restoreRouteData:(nullable NSData *)data;
- (void)controllerDisconnected;
@end

NS_ASSUME_NONNULL_END
