#include "vbb/buffer_pool.hpp"

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

using namespace std::chrono_literals;

TEST(BufferPool, LendsEachBufferToOneHolderAndTakesItBack) {
  vbb::BufferPool<std::vector<float>> pool(2, [] { return std::vector<float>(16, 1.0f); });
  EXPECT_EQ(pool.available(), 2u);
  {
    const auto a = pool.acquire();
    const auto b = pool.acquire();
    ASSERT_TRUE(a && b);
    EXPECT_NE(a.get(), b.get());
    EXPECT_EQ(a->size(), 16u);
    EXPECT_EQ(pool.available(), 0u);
  }  // both handles are destroyed here, and the buffers given back
  EXPECT_EQ(pool.available(), 2u);
}

TEST(BufferPool, ReusesTheSameMemory) {
  vbb::BufferPool<std::vector<float>> pool(1, [] { return std::vector<float>(4); });
  const float* memory = nullptr;
  {
    const auto first = pool.acquire();
    memory = first->data();
    (*first)[0] = 5.0f;
  }
  const auto again = pool.acquire();
  EXPECT_EQ(again->data(), memory);  // the same buffer, not a new allocation
  EXPECT_EQ((*again)[0], 5.0f);      // with its contents as they were left
}

TEST(BufferPool, MakesAcquireWaitUntilABufferIsGivenBack) {
  vbb::BufferPool<int> pool(1, [] { return 0; });
  auto held = pool.acquire();
  std::atomic<bool> acquired{false};
  std::jthread waiter([&] { acquired = pool.acquire() != nullptr; });
  // The waiter has to wait. Had it not, it would have finished well within this time.
  std::this_thread::sleep_for(50ms);
  EXPECT_FALSE(acquired);
  held.reset();  // the buffer is given back
  waiter.join();
  EXPECT_TRUE(acquired);
}

TEST(BufferPool, WakesAWaitingAcquireWhenClosed) {
  vbb::BufferPool<int> pool(1, [] { return 0; });
  const auto held = pool.acquire();
  bool got_one = true;
  std::jthread waiter([&] { got_one = pool.acquire() != nullptr; });
  // By now acquire() is most likely waiting, but the test is correct either way.
  std::this_thread::sleep_for(20ms);
  pool.close();
  waiter.join();
  EXPECT_FALSE(got_one);
}

TEST(BufferPool, NeedsAtLeastOneBuffer) {
  EXPECT_THROW({ const vbb::BufferPool<int> pool(0, [] { return 0; }); }, std::invalid_argument);
}
