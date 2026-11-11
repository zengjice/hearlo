#import "../Bridge/BridgeProtocol.h"

NS_ASSUME_NONNULL_BEGIN
@protocol HearloTestEndpointProtocol
- (void)readEndpointWithReply:(void (^)(NSXPCListenerEndpoint *))reply;
@end
FOUNDATION_EXPORT NSXPCInterface *HearloTestEndpointInterface(void);
FOUNDATION_EXPORT NSXPCListenerEndpoint * _Nullable HearloTestEndpoint(void);
NS_ASSUME_NONNULL_END
