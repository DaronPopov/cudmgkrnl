#include "execution/command_access.hpp"
#include <array>
#include <cstdlib>
using namespace cudmgkrnl;
using namespace cudmgkrnl::detail;
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    if (!(x))                                                                                      \
      std::abort();                                                                                \
  } while (false)
int main() {
  std::array<CommandAccess, 2> batch{};
  batch[0].count = batch[1].count = 1;
  batch[0].buffers[0] = {1, 0, 1, AccessMode::Read};
  batch[1].buffers[0] = {1, 0, 1, AccessMode::Read};
  CHECK(independent_batch(batch) == BatchAccessResult::Independent);
  for (auto a : {AccessMode::Read, AccessMode::Write, AccessMode::ReadWrite})
    for (auto b : {AccessMode::Read, AccessMode::Write, AccessMode::ReadWrite}) {
      batch[0].buffers[0].mode = a;
      batch[1].buffers[0].mode = b;
      CHECK(independent_batch(batch) == (a == AccessMode::Read && b == AccessMode::Read
                                             ? BatchAccessResult::Independent
                                             : BatchAccessResult::Conflict));
    }
  batch[1].buffers[0].slot = 1;
  CHECK(independent_batch(batch) == BatchAccessResult::Independent);
  batch[1].buffers[0].slot = 0;
  batch[1].buffers[0].generation = 2;
  CHECK(independent_batch(batch) == BatchAccessResult::Invalid);
  batch[1].buffers[0].generation = 1;
  batch[1].buffers[0].owner = 2;
  CHECK(independent_batch(batch) == BatchAccessResult::Invalid);
  batch[1].buffers[0].owner = 1;
  batch[1].buffers[0].generation = 0;
  CHECK(independent_batch(batch) == BatchAccessResult::Invalid);
  batch[1].buffers[0].generation = 1;
  batch[1].buffers[0].mode = static_cast<AccessMode>(0);
  CHECK(independent_batch(batch) == BatchAccessResult::Invalid);
  batch[1].buffers[0].mode = AccessMode::Read;
  batch[0].count = 9;
  CHECK(independent_batch(batch) == BatchAccessResult::Invalid);
  batch[0].count = 0;
  CHECK(independent_batch(batch) == BatchAccessResult::Invalid);
  CHECK(independent_batch({}) == BatchAccessResult::Invalid);
  std::array<CommandAccess, 9> oversized{};
  CHECK(independent_batch(oversized) == BatchAccessResult::Invalid);
  std::array<CommandAccess, 8> full{};
  for (unsigned c = 0; c < 8; ++c) {
    full[c].count = 8;
    for (unsigned i = 0; i < 8; ++i)
      full[c].buffers[i] = {1, c * 8 + i, 1, AccessMode::Write};
  }
  CHECK(independent_batch(full) == BatchAccessResult::Independent);
  full[7].buffers[7] = full[0].buffers[0];
  CHECK(independent_batch(full) == BatchAccessResult::Conflict);
  CommandAccess aliases;
  aliases.count = 2;
  aliases.buffers[0] = aliases.buffers[1] = {1, 0, 1, AccessMode::Read};
  CHECK(independent_batch(std::span(&aliases, 1)) == BatchAccessResult::Independent);
  aliases.buffers[1].mode = AccessMode::Write;
  CHECK(independent_batch(std::span(&aliases, 1)) == BatchAccessResult::Conflict);
}
