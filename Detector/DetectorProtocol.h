#import <Foundation/Foundation.h>
#include <stdint.h>

NS_ASSUME_NONNULL_BEGIN

@protocol HearloDetectorProtocol
- (void)configureModel:(NSString *)model threshold:(float)threshold gain:(float)gain revision:(uint64_t)revision
                 reply:(void (^)(NSString *backend, NSError * _Nullable error))reply;
- (void)readResourcesWithReply:(void (^)(NSDictionary<NSString *, id> *resources))reply;

- (void)configureThreshold:(float)threshold
                      gain:(float)gain
                  revision:(uint64_t)revision
                     reply:(void (^)(NSError * _Nullable error))reply;

// Audio is native Float32, 16kHz mono, exactly 10ms or 20ms. Only one request
// may be in flight. Reply intervals use the request's analysis generation.
- (void)processAudio:(NSData *)audio
         streamEpoch:(uint64_t)streamEpoch
          generation:(uint64_t)generation
         firstSample:(uint64_t)firstSample
      configRevision:(uint64_t)configRevision
               reply:(void (^)(NSArray<NSDictionary<NSString *, NSNumber *> *> *spans,
                               uint64_t nextSample, uint64_t processingWallUS,
                               uint64_t processingCPUUS, NSError * _Nullable error))reply;
@end

NSXPCInterface *HearloDetectorInterface(void);

NS_ASSUME_NONNULL_END
