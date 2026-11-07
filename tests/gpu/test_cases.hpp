#pragma once

#include <array>
#include <cstddef>

namespace cudmgkrnl::tests {

void test_transfer_confirmation_recovery();
void test_fault_recovery();
void test_host_interleavings();
void test_activation_drain_stress(unsigned cycles);
void test_epoch_replacement();
void test_epoch_transitions_and_identity();
std::array<float, 193> test_allocation_lifecycle();
void test_submission_lifecycle(const std::array<float, 193>& input);
void test_ordinary_destructor(const std::array<float, 193>& input);
void test_persistent_dispatcher(const std::array<float, 193>& input);
void test_shutdown_and_cleanup(const std::array<float, 193>& input);

}  // namespace cudmgkrnl::tests
