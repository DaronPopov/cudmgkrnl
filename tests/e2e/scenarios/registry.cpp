#include "scenario_functions.hpp"
#include <vector>
namespace e2e {
using namespace e2e::scenarios;
std::vector<Scenario> register_scenarios() {
  return {
      {"runtime-lifecycle", "smoke",
       "start, execute, synchronize, shutdown, and post-shutdown contract", runtime_lifecycle},
      {"ordinary-add", "smoke", "one ordinary AddFloat with CPU-oracle checking",
       ordinary_smoke_add},
      {"ordinary-boundaries", "correctness",
       "AddFloat correctness at dispatch and irregular size boundaries", ordinary_correctness},
      {"buffer-lifecycle", "correctness",
       "buffer upload/download ownership, stale and foreign handles", buffer_lifecycle},
      {"runtime-reinitialization", "integration",
       "start new runtimes after pool release and slot reuse", runtime_reinitialization},
      {"persistent-add", "correctness", "multiple epoch-scoped commands, completion and retirement",
       persistent_correctness},
      {"sequential-epochs", "integration", "same runtime allocations reused across retired epochs",
       sequential_epochs},
      {"invalid-operations", "integration",
       "documented invalid input categories and bounded capacity", invalid_operations},
      {"resource-accounting", "integration", "logical live allocations and epoch command counters",
       resource_accounting},
      {"epoch-history-shutdown", "integration",
       "bounded retirement history and active-epoch shutdown", epoch_history_and_shutdown},
      {"seeded-state-machine", "stress", "reproducible public-operation state model",
       [](const Config &c) { return seeded_state_machine(c, false); }},
      {"seeded-soak", "soak", "bounded long seeded operation/resource soak",
       [](const Config &c) { return seeded_state_machine(c, true); }},
      {"reduction-stress", "stress",
       "seeded mixed mapped and SumFloat command sequence across epochs", reduction_stress},
      {"reduction-soak", "soak", "10,000-command reduction-containing lifecycle soak",
       reduction_soak},
      {"performance", "performance",
       "runtime, memory, submission, epoch and throughput measurements", performance},
  };
}

bool scenario_in_suite(const Scenario &scenario, const std::string &suite) {
  if (scenario.name == suite)
    return true;
  if (suite == "all")
    return true;
  if (suite == "smoke")
    return scenario.category == "smoke";
  if (suite == "correctness")
    return scenario.category == "smoke" || scenario.category == "correctness";
  if (suite == "integration")
    return scenario.category == "smoke" || scenario.category == "correctness" ||
           scenario.category == "integration";
  if (suite == "stress")
    return scenario.category == "stress";
  if (suite == "soak")
    return scenario.category == "soak";
  if (suite == "performance")
    return scenario.category == "performance";
  return false;
}

} // namespace e2e
