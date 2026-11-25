#pragma once
#include "../harness.hpp"
namespace e2e::scenarios {
ScenarioResult runtime_lifecycle(const Config &);
ScenarioResult ordinary_smoke_add(const Config &);
ScenarioResult buffer_lifecycle(const Config &);
ScenarioResult runtime_reinitialization(const Config &);
ScenarioResult ordinary_correctness(const Config &);
ScenarioResult persistent_correctness(const Config &);
ScenarioResult sequential_epochs(const Config &);
ScenarioResult invalid_operations(const Config &);
ScenarioResult resource_accounting(const Config &);
ScenarioResult epoch_history_and_shutdown(const Config &);
ScenarioResult seeded_state_machine(const Config &);
ScenarioResult seeded_state_machine(const Config &, bool);
ScenarioResult performance(const Config &);
ScenarioResult reduction_stress(const Config &);
ScenarioResult reduction_soak(const Config &);
} // namespace e2e::scenarios
