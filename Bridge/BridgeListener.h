#import "BridgeController.h"

NS_ASSUME_NONNULL_BEGIN
@interface HearloBridgeListener : NSObject <NSXPCListenerDelegate>
- (nullable instancetype)initWithController:(HearloBridgeController *)controller listener:(NSXPCListener *)listener;
@end
NS_ASSUME_NONNULL_END
