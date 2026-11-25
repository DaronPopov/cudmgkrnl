#include "runtime_test_hooks.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <thread>

int main() {
  using namespace cudmgkrnl::detail::testing;
  try {
    {
      Gate gate(std::chrono::milliseconds(500));
      set_gate(Point::SubmitLocked, &gate);
      std::exception_ptr error;
      std::thread worker([&] {
        try {
          checkpoint(Point::SubmitLocked);
        } catch (...) {
          error = std::current_exception();
        }
      });
      if (!gate.wait_until_reached(std::chrono::milliseconds(100))) {
        gate.release();
        worker.join();
        throw std::runtime_error("checkpoint did not acknowledge arrival");
      }
      gate.release();
      worker.join();
      if (error)
        std::rethrow_exception(error);
    }
    {
      Gate gate(std::chrono::milliseconds(5));
      set_gate(Point::SubmitLocked, &gate);
      bool timed_out = false;
      try {
        checkpoint(Point::SubmitLocked);
      } catch (const std::runtime_error &) {
        timed_out = true;
      }
      if (!timed_out)
        throw std::runtime_error("unreleased checkpoint did not fail at its deadline");
    }
    std::cout << "PASS: test gate acknowledgment and bounded timeout\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
