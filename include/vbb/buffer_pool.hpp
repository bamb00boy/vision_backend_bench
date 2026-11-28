#pragma once
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace vbb {

// A fixed set of buffers, made once, which are lent out one at a time by acquire(). A buffer is
// given back automatically when its handle is destroyed, so no buffer is allocated per frame and
// none can be forgotten. Every handle taken from a pool must be destroyed before the pool is.
template <class T>
class BufferPool {
 public:
  // The deleter of a handle: the buffer is given back to its pool instead of being freed.
  class Returner {
   public:
    Returner() = default;
    explicit Returner(BufferPool* pool) : pool_(pool) {}
    void operator()(T* buffer) const {
      if (pool_ != nullptr) pool_->give_back(buffer);
    }

   private:
    BufferPool* pool_ = nullptr;
  };
  using Handle = std::unique_ptr<T, Returner>;

  // `count` buffers are made, each by a call of `make`.
  BufferPool(std::size_t count, const std::function<T()>& make) {
    if (count == 0) throw std::invalid_argument("at least 1 buffer is needed in a pool");
    for (std::size_t i = 0; i < count; ++i) {
      buffers_.push_back(std::make_unique<T>(make()));
      free_.push_back(buffers_.back().get());
    }
  }
  BufferPool(const BufferPool&) = delete;
  BufferPool& operator=(const BufferPool&) = delete;
  ~BufferPool() = default;

  // A free buffer, after waiting while all of them are lent out; an empty handle once the pool is
  // closed. The buffer most recently given back is lent out first, so as few distinct buffers as
  // possible are used, and they stay warm in the caches.
  Handle acquire() {
    std::unique_lock lock(mutex_);
    returned_.wait(lock, [&] { return !free_.empty() || closed_; });
    if (closed_) return Handle(nullptr, Returner(this));
    T* buffer = free_.back();
    free_.pop_back();
    return Handle(buffer, Returner(this));
  }

  // Every thread waiting in acquire() is woken and given an empty handle, as are later callers.
  void close() {
    {
      const std::scoped_lock lock(mutex_);
      closed_ = true;
    }
    returned_.notify_all();
  }

  // The number of buffers that aren't lent out.
  [[nodiscard]] std::size_t available() const {
    const std::scoped_lock lock(mutex_);
    return free_.size();
  }

 private:
  void give_back(T* buffer) {
    {
      const std::scoped_lock lock(mutex_);
      free_.push_back(buffer);
    }
    returned_.notify_one();
  }

  mutable std::mutex mutex_;
  std::condition_variable returned_;
  std::vector<std::unique_ptr<T>> buffers_;  // every buffer, owned here
  std::vector<T*> free_;                     // those not lent out
  bool closed_ = false;
};

}  // namespace vbb
