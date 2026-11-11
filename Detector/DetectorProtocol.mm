#import "DetectorProtocol.h"

NSXPCInterface *HearloDetectorInterface(void) {
    NSXPCInterface *interface = [NSXPCInterface interfaceWithProtocol:@protocol(HearloDetectorProtocol)];
    [interface setClasses:[NSSet setWithObjects:NSDictionary.class, NSString.class, NSNumber.class, nil]
              forSelector:@selector(readResourcesWithReply:) argumentIndex:0 ofReply:YES];
    [interface setClasses:[NSSet setWithObjects:NSArray.class, NSDictionary.class, NSString.class, NSNumber.class, nil]
              forSelector:@selector(processAudio:streamEpoch:generation:firstSample:configRevision:reply:)
            argumentIndex:0 ofReply:YES];
    return interface;
}
