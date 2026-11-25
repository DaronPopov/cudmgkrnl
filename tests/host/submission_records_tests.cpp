#include "execution/submission_records.hpp"
#include <cstdlib>
#include <thread>
#include <type_traits>
using namespace cudmgkrnl;
using namespace cudmgkrnl::detail;
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x))                                                                                      \
      std::abort();                                                                                \
  } while (false)
int main() {
  static_assert(!std::is_copy_constructible_v<SubmissionObservation>);
  SubmissionRecords records;
  records.initialize(1);
  auto i = records.acquire_reusable();
  auto &r = records.at(i);
  r.epoch_generation = 7;
  r.status = SubmissionState::Executing;
  auto first = records.observe(i, 1, 7);
  auto second = records.observe(i, 1, 7);
  r.status = SubmissionState::Completed;
  CHECK(records.snapshot(i, 1, 7).state == SubmissionState::Completed);
  auto full = [&] {
    bool rejected = false;
    try {
      (void)records.acquire_reusable();
    } catch (const std::length_error &) {
      rejected = true;
    }
    CHECK(rejected);
  };
  full();
  first = std::move(first); // self move retains claim
  second = {};
  full();
  std::thread release([held = std::move(first)] {});
  release.join();
  CHECK(records.acquire_reusable() == i);
  CHECK(r.generation == 2);
  bool stale = false;
  try {
    (void)records.observe(i, 1, 7);
  } catch (const std::logic_error &) {
    stale = true;
  }
  CHECK(stale);
  r.status = SubmissionState::Failed;
  r.error = "failure";
  r.references_held = true;
  CHECK(records.snapshot(i, 2, 7).error == "failure");
  full(); // no observers does not authorize releasing GPU references
  SubmissionObservation survivor;
  {
    SubmissionRecords temporary;
    temporary.initialize(1);
    auto slot = temporary.acquire_reusable();
    survivor = temporary.observe(slot, 1, 0);
  }
  survivor = {}; // counter lifetime survives table teardown
}
