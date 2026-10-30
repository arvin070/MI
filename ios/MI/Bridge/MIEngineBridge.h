#import <Foundation/Foundation.h>
NS_ASSUME_NONNULL_BEGIN
@interface MIEngineBridge : NSObject
- (BOOL)open:(NSString *)resources storage:(NSString *)storage error:(NSError **)error;
- (nullable NSString *)execute:(NSString *)request error:(NSError **)error;
@end
NS_ASSUME_NONNULL_END
