/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once
#include "Interfaces/PlanarMaterialCut.h"
#include "Systems/SystemCollectives.h"
#include <optional>

namespace svmp::FE::systems::detail {

struct PlanarMaterialProducerEpoch {
    std::optional<std::uint64_t> distributed_mesh;
    std::vector<std::uint64_t> words;
};

/// Capture locally inside a collective preparation phase, after matching the
/// public domain with its registered producer.
[[nodiscard]] PlanarMaterialProducerEpoch planarMaterialProducerEpoch(
    const interfaces::PlanarMaterialCut& cut, const CollectiveCommunicator& comm);
/// Distributed producers register global digests. Caller-routed cuts may have
/// different visible subsets. Reconcile their shared receiving vertices and
/// parent charts, material replicas and routing.
void requirePlanarMaterialProducerAgreement(const interfaces::PlanarMaterialCut& cut,
    const PlanarMaterialProducerEpoch& epoch, const CollectiveCommunicator& comm);

} // namespace svmp::FE::systems::detail
