#include "vbb/types.hpp"

#include <gtest/gtest.h>

TEST(ModelInput, CountsItsElements) {
  const vbb::ModelInput input{.shape = {1, 3, 416, 416}};
  EXPECT_EQ(input.count(), 519168u);  // 1 x 3 x 416 x 416
}
