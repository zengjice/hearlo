#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@protocol HearloBridgeProtocol
- (void)readStateWithReply:(void (NS_SWIFT_SENDABLE ^)(NSData *state))reply;
- (void)readOutputsWithReply:(void (NS_SWIFT_SENDABLE ^)(NSData *outputs, NSString * _Nullable error))reply;
- (void)startApplication:(NSString *)applicationPath outputUID:(NSString *)outputUID
      processingEnabled:(BOOL)enabled strength:(NSString *)strength
                  reply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)startApplication:(NSString *)applicationPath outputUID:(NSString *)outputUID
      processingEnabled:(BOOL)enabled strength:(NSString *)strength model:(NSString *)model
                  reply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)setProcessingModel:(NSString *)model reply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)markEffectSampleWithReply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)setEffectSamplingEnabled:(BOOL)enabled reply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)setProcessingEnabled:(BOOL)enabled reply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)setProcessingStrength:(NSString *)strength reply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)switchOutputUID:(NSString *)outputUID reply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
- (void)stopWithReply:(void (NS_SWIFT_SENDABLE ^)(NSString * _Nullable error))reply;
@end

FOUNDATION_EXPORT NSXPCInterface *HearloBridgeInterface(void);
FOUNDATION_EXPORT NSDictionary<NSString *, id> *HearloProcessResources(void);
FOUNDATION_EXPORT NSString * _Nullable HearloPeerRequirement(NSString *identifier);
NS_ASSUME_NONNULL_END
