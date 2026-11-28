#include "vbb/bounded_queue.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

using namespace std::chrono_literals;

TEST(BoundedQueue, KeepsItemsInOrder) {
  vbb::BoundedQueue<int> q(3);
  for (int i = 0; i < 3; ++i) ASSERT_TRUE(q.push(i));
  for (int i = 0; i < 3; ++i) EXPECT_EQ(q.pop(), std::optional<int>(i));
}

TEST(BoundedQueue, HandsOutWhatIsLeftAfterBeingClosed) {
  vbb::BoundedQueue<int> q(4);
  ASSERT_TRUE(q.push(1));
  ASSERT_TRUE(q.push(2));
  q.close();
  EXPECT_FALSE(q.push(3));  // refused once the queue is closed
  EXPECT_EQ(q.pop(), std::optional<int>(1));
  EXPECT_EQ(q.pop(), std::optional<int>(2));
  EXPECT_EQ(q.pop(), std::nullopt);  // closed and empty: the end
}

TEST(BoundedQueue, MovesItemsThatCantBeCopied) {
  vbb::BoundedQueue<std::unique_ptr<int>> q(1);
  ASSERT_TRUE(q.push(std::make_unique<int>(7)));
  const std::optional<std::unique_ptr<int>> item = q.pop();
  if (!item || !*item) FAIL() << "the item didn't come out of the queue";
  EXPECT_EQ(**item, 7);
}

TEST(BoundedQueue, MakesPushWaitWhileFull) {
  vbb::BoundedQueue<int> q(2);
  ASSERT_TRUE(q.push(1));
  ASSERT_TRUE(q.push(2));
  std::atomic<bool> pushed{false};
  std::thread producer([&] {
    (void)q.push(3);
    pushed = true;
  });
  // The third push has to wait. Had it not, it would have finished well within this time.
  std::this_thread::sleep_for(50ms);
  EXPECT_FALSE(pushed);
  EXPECT_EQ(q.pop(), std::optional<int>(1));  // room is made
  producer.join();
  EXPECT_TRUE(pushed);
  EXPECT_EQ(q.pop(), std::optional<int>(2));
  EXPECT_EQ(q.pop(), std::optional<int>(3));
}

TEST(BoundedQueue, WakesAWaitingPopWhenClosed) {
  vbb::BoundedQueue<int> q(1);
  std::optional<int> got = 0;
  std::thread consumer([&] { got = q.pop(); });
  // By now pop() is most likely waiting, but the test is correct either way.
  std::this_thread::sleep_for(20ms);
  q.close();
  consumer.join();
  EXPECT_EQ(got, std::nullopt);
}

TEST(BoundedQueue, WakesAWaitingPushWhenClosed) {
  vbb::BoundedQueue<int> q(1);
  ASSERT_TRUE(q.push(1));
  bool accepted = true;
  std::thread producer([&] { accepted = q.push(2); });
  std::this_thread::sleep_for(20ms);
  q.close();
  producer.join();
  EXPECT_FALSE(accepted);
}

TEST(BoundedQueue, PassesEveryItemOnceBetweenManyThreads) {
  // 1000 numbers are pushed through a small queue by each of 4 producers, and taken out by 4
  // consumers. Every number must arrive exactly once, and each producer's numbers in the order they
  // were pushed. Under ThreadSanitizer, the locking is checked as well.
  constexpr int kProducers = 4;
  constexpr int kEach = 1000;
  vbb::BoundedQueue<int> q(8);
  std::vector<std::vector<int>> received(4);
  std::vector<std::thread> consumers;
  consumers.reserve(received.size());
  for (std::vector<int>& mine : received) {
    consumers.emplace_back([&q, &mine] {
      while (const std::optional<int> v = q.pop()) mine.push_back(*v);
    });
  }
  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&q, p] {
      for (int i = 0; i < kEach; ++i) (void)q.push(p * kEach + i);
    });
  }
  for (std::thread& t : producers) t.join();
  q.close();  // everything has been pushed, so the queue is closed and the consumers can finish
  for (std::thread& t : consumers) t.join();

  std::vector<int> all;
  for (const std::vector<int>& mine : received) {
    for (int p = 0; p < kProducers; ++p) {
      std::vector<int> from_p;
      std::ranges::copy_if(mine, std::back_inserter(from_p), [p](int v) { return v / kEach == p; });
      EXPECT_TRUE(std::ranges::is_sorted(from_p)) << "producer " << p << "'s order was lost";
    }
    all.insert(all.end(), mine.begin(), mine.end());
  }
  std::ranges::sort(all);
  std::vector<int> expected(static_cast<std::size_t>(kProducers * kEach));
  std::iota(expected.begin(), expected.end(), 0);
  EXPECT_EQ(all, expected);
}

TEST(BoundedQueue, NeedsRoomForAtLeastOneItem) {
  EXPECT_THROW({ const vbb::BoundedQueue<int> q(0); }, std::invalid_argument);
}
