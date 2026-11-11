#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <type_traits>

namespace hearlo {

// One producer and one consumer. Neither endpoint waits for the other.
template <typename T, size_t Capacity>
class SPSCQueue {
    static_assert(Capacity > 1);
    static_assert(std::is_trivially_copyable_v<T>);
public:
    bool push(const T& item) noexcept {
        const auto write = write_.load(std::memory_order_relaxed);
        const auto next = (write + 1) % Capacity;
        if (next == read_.load(std::memory_order_acquire)) return false;
        items_[write] = item;
        write_.store(next, std::memory_order_release);
        return true;
    }

    bool pop(T& item) noexcept {
        const auto read = read_.load(std::memory_order_relaxed);
        if (read == write_.load(std::memory_order_acquire)) return false;
        item = items_[read];
        read_.store((read + 1) % Capacity, std::memory_order_release);
        return true;
    }

    // Consumer only. The item remains valid until that consumer calls pop().
    const T* front() const noexcept {
        const auto read = read_.load(std::memory_order_relaxed);
        return read == write_.load(std::memory_order_acquire) ? nullptr : &items_[read];
    }

    // Consumer only. The producer may add items after this snapshot.
    size_t size() const noexcept {
        const auto read = read_.load(std::memory_order_relaxed);
        const auto write = write_.load(std::memory_order_acquire);
        return (write + Capacity - read) % Capacity;
    }

private:
    std::array<T, Capacity> items_{};
    alignas(64) std::atomic<size_t> write_{0};
    alignas(64) std::atomic<size_t> read_{0};
};

}
