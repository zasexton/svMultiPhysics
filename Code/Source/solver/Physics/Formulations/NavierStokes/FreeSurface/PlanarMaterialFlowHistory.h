/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#pragma once

#include "FE/Systems/PlanarMaterialP1Projection.h"
#include "FE/TimeStepping/TimeHistory.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace svmp::Physics::formulations::navier_stokes::free_surface
{

/// During the final reversible gate the reconstructed endpoint is in u().
/// After native step acceptance it is in uPrev().
enum class PlanarMaterialFlowTimeLevel { Accepted, CandidateEndpoint };

/// Committed first-order flow state on the material support and the native
/// history of the unrelated FE fields.
class PlanarMaterialFlowHistory
{
  public:
    [[nodiscard]] FE::Real velocity(FE::GlobalIndex row, FE::LocalIndex component) const;
    [[nodiscard]] FE::Real pressure(FE::GlobalIndex row) const;
    [[nodiscard]] std::optional<FE::Real>
    velocityRate(FE::GlobalIndex row, FE::LocalIndex component) const;

  private:
    struct Data;
    explicit PlanarMaterialFlowHistory(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

    std::shared_ptr<const Data> data_;

    friend PlanarMaterialFlowHistory capturePlanarMaterialFlowHistory(
        const FE::systems::FESystem&, const FE::timestepping::TimeHistory&, FE::FieldId, FE::FieldId,
        const FE::dofs::PlanarMaterialP1Layout&, const FE::interfaces::PlanarMaterialCut&, PlanarMaterialFlowTimeLevel);

    friend FE::timestepping::TimeHistory restorePlanarMaterialFlowHistory(
        const PlanarMaterialFlowHistory&, const FE::dofs::PlanarMaterialP1Layout&,
        const FE::dofs::PlanarMaterialP1Layout&, const FE::interfaces::PlanarMaterialCut&,
        const FE::systems::FESystem&, const FE::backends::BackendFactory&, int,
        const FE::systems::PlanarMaterialSourceDensity&);
};

/// Collective on the system's communicator. Capture before replacing its DOF
/// layout. The source can have ordinary nodal P1 or material-restricted P1
/// coefficients. Provide at least the two solution slots used by the native
/// generalized-alpha loop. Slot 1 holds the accepted endpoint, including pressure.
[[nodiscard]] PlanarMaterialFlowHistory capturePlanarMaterialFlowHistory(
    const FE::systems::FESystem& system, const FE::timestepping::TimeHistory& history,
    FE::FieldId velocity, FE::FieldId pressure, const FE::dofs::PlanarMaterialP1Layout& source_layout,
    const FE::interfaces::PlanarMaterialCut& source_cut);
[[nodiscard]] PlanarMaterialFlowHistory capturePlanarMaterialFlowHistory(
    const FE::systems::FESystem& system, const FE::timestepping::TimeHistory& history,
    FE::FieldId velocity, FE::FieldId pressure, const FE::dofs::PlanarMaterialP1Layout& source_layout,
    const FE::interfaces::PlanarMaterialCut& source_cut, PlanarMaterialFlowTimeLevel level);

/// Collective on the receiving system's communicator. Set up the system with
/// the arriving restricted fields before calling this function. Both systems
/// use the same fixed background, field IDs and communicator. All ranks must
/// select the same accepted state and its source layout. The receiving factory
/// must create vectors for the prepared receiving layout.
///
/// Each accepted velocity and pressure slot transfers its own time level.
/// The accepted endpoint seeds a new iterate. A candidate endpoint transfers
/// its reconstructed u() separately before native acceptance shifts history.
/// Unrelated fields retain all their slots. Density is evaluated in the
/// source chart, and dtPrev is the full previous accepted interval.
[[nodiscard]] FE::timestepping::TimeHistory restorePlanarMaterialFlowHistory(
    const PlanarMaterialFlowHistory& captured, const FE::dofs::PlanarMaterialP1Layout& source_layout,
    const FE::dofs::PlanarMaterialP1Layout& target_layout, const FE::interfaces::PlanarMaterialCut& arriving,
    const FE::systems::FESystem& receiving_system, const FE::backends::BackendFactory& receiving_factory,
    int quadrature_order, const FE::systems::PlanarMaterialSourceDensity& density = {});

/// Collective native restart on the accepted, material-restricted cut. The packet
/// identifies the fixed mesh, carried geometry, named fields and physical basis
/// rows. Each rank receives the same words, including every native vector slot.
[[nodiscard]] std::vector<std::uint64_t> packPlanarMaterialTimeHistory(
    const FE::systems::FESystem& system, const FE::timestepping::TimeHistory& history,
    FE::FieldId velocity, FE::FieldId pressure, const FE::dofs::PlanarMaterialP1Layout& layout,
    const FE::interfaces::PlanarMaterialCut& cut);

/// Install the restored geometry and its restricted field maps before calling
/// this collective. The receiving factory uses the prepared system's layout.
/// Each native vector must have exactly one backend owner per global FE row
/// and compatible assembly and halo participation on one communication context.
/// Each ordered halo send must identify the FE rows expected by its peer.
[[nodiscard]] FE::timestepping::TimeHistory restorePlanarMaterialTimeHistory(
    const FE::systems::FESystem& system, const FE::backends::BackendFactory& factory,
    FE::FieldId velocity, FE::FieldId pressure, const FE::dofs::PlanarMaterialP1Layout& layout,
    const FE::interfaces::PlanarMaterialCut& cut, std::span<const std::uint64_t> words);

} // namespace svmp::Physics::formulations::navier_stokes::free_surface
