#import "BridgeProtocol.h"
#import <Security/Security.h>
#include "../Shared/ProcessResourcesJSON.h"

NSDictionary<NSString *, id> *HearloProcessResources(void) {
    return hearlo::processResourcesJSON();
}

NSXPCInterface *HearloBridgeInterface(void) {
    return [NSXPCInterface interfaceWithProtocol:@protocol(HearloBridgeProtocol)];
}

NSString *HearloPeerRequirement(NSString *identifier) {
    SecCodeRef code = nullptr;
    if (SecCodeCopySelf(kSecCSDefaultFlags, &code) != errSecSuccess) return nil;
    CFDictionaryRef info = nullptr;
    const auto status = SecCodeCopySigningInformation(code, kSecCSSigningInformation, &info);
    CFRelease(code);
    if (status != errSecSuccess) return nil;
    NSDictionary *values = CFBridgingRelease(info);
    NSString *team = values[(__bridge NSString *)kSecCodeInfoTeamIdentifier];
    if (![team isKindOfClass:NSString.class] || !team.length) return nil;
    return [NSString stringWithFormat:@"anchor apple generic and certificate leaf[subject.OU] = \"%@\" and identifier \"%@\"", team, identifier];
}
