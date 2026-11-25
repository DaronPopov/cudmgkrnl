#include "command_access.hpp"

namespace cudmgkrnl::detail {
BatchAccessResult independent_batch(std::span<const CommandAccess> commands) {
  constexpr unsigned max_commands = 8;
  if (commands.empty() || commands.size() > max_commands)
    return BatchAccessResult::Invalid;
  std::uint64_t owner = 0;
  for (const auto &command : commands) {
    if (command.count == 0 || command.count > CommandAccess::capacity)
      return BatchAccessResult::Invalid;
    for (unsigned i = 0; i < command.count; ++i) {
      const auto &a = command.buffers[i];
      if (!a.owner || !a.generation ||
          (a.mode != AccessMode::Read && a.mode != AccessMode::Write &&
           a.mode != AccessMode::ReadWrite))
        return BatchAccessResult::Invalid;
      if (!owner)
        owner = a.owner;
      if (a.owner != owner)
        return BatchAccessResult::Invalid;
    }
  }
  bool conflict = false;
  for (unsigned c = 0; c < commands.size(); ++c) {
    for (unsigned i = 0; i < commands[c].count; ++i) {
      const auto &a = commands[c].buffers[i];
      for (unsigned d = c; d < commands.size(); ++d) {
        for (unsigned j = (c == d ? i + 1 : 0); j < commands[d].count; ++j) {
          const auto &b = commands[d].buffers[j];
          if (a.slot != b.slot)
            continue;
          if (a.generation != b.generation)
            return BatchAccessResult::Invalid;
          if (a.mode != AccessMode::Read || b.mode != AccessMode::Read)
            conflict = true;
        }
      }
    }
  }
  return conflict ? BatchAccessResult::Conflict : BatchAccessResult::Independent;
}
} // namespace cudmgkrnl::detail
