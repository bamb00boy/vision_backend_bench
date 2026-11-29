#pragma once
// Helpers shared by the backends written in Objective-C++ (included from .mm files only).
#include <exception>
#include <string>

#import <Foundation/Foundation.h>

namespace vbb::apple {

// `f` is run in an autorelease pool of its own, for the objects that Apple's frameworks hand back
// "autoreleased"; vbb's threads have no pool otherwise. An exception from `f` is caught inside the
// pool and thrown again after it, so that the pool is always left in the normal way.
template <class F>
void in_autorelease_pool(F&& f) {
  std::exception_ptr error;
  @autoreleasepool {
    try {
      f();
    } catch (...) {
      error = std::current_exception();
    }
  }
  if (error) std::rethrow_exception(error);
}

// The numbers of `values` as an NSArray, such as a shape.
template <class T>
NSArray<NSNumber*>* numbers(const T& values) {
  NSMutableArray<NSNumber*>* a = [NSMutableArray arrayWithCapacity:values.size()];
  for (const auto v : values) [a addObject:@(static_cast<long long>(v))];
  return a;
}

// The description of an error reported by one of Apple's frameworks.
inline std::string text(NSError* error) {
  return error != nil ? std::string(error.localizedDescription.UTF8String) : "no reason was given";
}

}  // namespace vbb::apple
