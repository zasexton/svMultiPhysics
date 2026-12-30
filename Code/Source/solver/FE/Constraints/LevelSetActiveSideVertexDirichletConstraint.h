/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#ifndef SVMP_FE_CONSTRAINTS_LEVELSETACTIVESIDEVERTEXDIRICHLETCONSTRAINT_H
#define SVMP_FE_CONSTRAINTS_LEVELSETACTIVESIDEVERTEXDIRICHLETCONSTRAINT_H

/**
 * @file LevelSetActiveSideVertexDirichletConstraint.h
 * @brief Dirichlet constraints for H1/Product DOFs outside a level-set side.
 */

#include "Constraints/SystemConstraint.h"
#include "Core/LogRecord.h"
#include "Core/Types.h"

#include <optional>
#include <string>

namespace svmp {
namespace FE {
namespace constraints {

enum class LevelSetConstraintSide {
    Negative,
    Positive,
};

class LevelSetActiveSideVertexDirichletConstraint final : public ISystemConstraint {
public:
    LevelSetActiveSideVertexDirichletConstraint(FieldId field,
                                                std::string level_set_field_name,
                                                LevelSetConstraintSide active_side,
                                                Real isovalue = Real{0.0},
                                                Real inactive_value = Real{0.0},
                                                int interface_marker = -1);

    void apply(const systems::FESystem& system, AffineConstraints& constraints) override;

    bool updateValues(const systems::FESystem& system,
                      AffineConstraints& constraints,
                      double time,
                      double dt) override;

    [[nodiscard]] bool isTimeDependent() const noexcept override { return false; }

    [[nodiscard]] ConstraintDependencyDeclaration dependencyDeclaration() const override;

    [[nodiscard]] systems::SetupStorageRequirements storageRequirements() const noexcept override;

    [[nodiscard]] std::string manifestDescription() const override;

    /**
     * The sign of every level-set vertex value against the isovalue (below,
     * equal, above or unordered), the support mode and the support cells of
     * each source in order (the retained volume rules' cells, then the
     * cut-adjacent facets' cell pairs), SVMP_ACTIVE_SIDE_LOCAL_SUPPORT, and
     * whether the logger admits the INFO record.  No key while sample DOFs
     * are requested or SVMP_ACTIVE_SIDE_SUPPORT_CHECK is set.
     */
    [[nodiscard]] std::optional<ConstraintInputKey> inputKey(const systems::FESystem& system) override;
    [[nodiscard]] bool statesInputKey() const noexcept override { return true; }
    /// Prints again the INFO record of the last apply, when the logger admits it.
    void onLinesKept(const systems::FESystem& system, const AffineConstraints& closed) override;

private:
    FieldId field_{INVALID_FIELD_ID};
    std::string level_set_field_name_{};
    LevelSetConstraintSide active_side_{LevelSetConstraintSide::Negative};
    Real isovalue_{Real{0.0}};
    Real inactive_value_{Real{0.0}};
    int interface_marker_{-1};
    // The INFO record of the last apply, when the logger admitted it; a kept
    // rebuild prints it again.
    std::optional<LogRecord> last_record_{};
};

} // namespace constraints
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_CONSTRAINTS_LEVELSETACTIVESIDEVERTEXDIRICHLETCONSTRAINT_H
