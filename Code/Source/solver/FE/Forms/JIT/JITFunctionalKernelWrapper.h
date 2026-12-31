#ifndef SVMP_FE_FORMS_JIT_JIT_FUNCTIONAL_KERNEL_WRAPPER_H
#define SVMP_FE_FORMS_JIT_JIT_FUNCTIONAL_KERNEL_WRAPPER_H

/**
 * @file JITFunctionalKernelWrapper.h
 * @brief FunctionalKernel adapter that can dispatch to the LLVM JIT backend
 *
 * JIT implementation:
 * - Wraps an existing interpreter FunctionalKernel and (when available) dispatches to
 *   a JIT-compiled kernel generated from a scalar FormExpr integrand.
 * - Falls back to the wrapped interpreter kernel on any compile/runtime
 *   unavailability.
 * - Compiled: element totals (evaluateCellTotal, evaluateCellTotalBatch,
 *   evaluateBoundaryFaceTotal) and the values at every quadrature point of
 *   one element (evaluateCellPoints, evaluateBoundaryFacePoints: the kernel
 *   writes KernelOutputViewV6::point_values).  The single-point calls and
 *   two-sided interface faces use the wrapped kernel.
 *
 * This header contains no LLVM dependencies.
 */

#include "Assembly/FunctionalAssembler.h"
#include "Forms/FormExpr.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>

namespace svmp {
namespace FE {
namespace forms {
namespace jit {

class JITCompiler;

class JITFunctionalKernelWrapper final : public assembly::FunctionalKernel {
public:
    enum class Domain : std::uint8_t {
        Cell,
        BoundaryFace
    };

    JITFunctionalKernelWrapper(std::shared_ptr<assembly::FunctionalKernel> fallback,
                               FormExpr integrand,
                               Domain domain,
                               JITOptions options);

    ~JITFunctionalKernelWrapper() override = default;

    JITFunctionalKernelWrapper(const JITFunctionalKernelWrapper&) = delete;
    JITFunctionalKernelWrapper& operator=(const JITFunctionalKernelWrapper&) = delete;

    [[nodiscard]] assembly::RequiredData getRequiredData() const noexcept override;
    [[nodiscard]] std::vector<assembly::FieldRequirement> fieldRequirements() const override;

    [[nodiscard]] bool hasCell() const noexcept override;
    [[nodiscard]] bool hasBoundaryFace() const noexcept override;

    [[nodiscard]] Real evaluateCell(const assembly::AssemblyContext& ctx, LocalIndex q) override;

    [[nodiscard]] Real evaluateCellTotal(const assembly::AssemblyContext& ctx) override;

    void evaluateCellPoints(const assembly::AssemblyContext& ctx, std::span<Real> values) override;

    [[nodiscard]] bool supportsCellTotalBatch() const noexcept override;

    void evaluateCellTotalBatch(std::span<const assembly::AssemblyContext* const> contexts,
                                std::span<Real> totals) override;

    [[nodiscard]] bool requiresTwoSidedInterfaceFace() const noexcept override
    {
        return fallback_->requiresTwoSidedInterfaceFace();
    }
    [[nodiscard]] Real evaluateInterfaceFace(const assembly::AssemblyContext& minus, const assembly::AssemblyContext& plus,
                                             LocalIndex q, int marker) override
    {
        return fallback_->evaluateInterfaceFace(minus, plus, q, marker);
    }

    [[nodiscard]] Real evaluateBoundaryFace(const assembly::AssemblyContext& ctx,
                                            LocalIndex q,
                                            int boundary_marker) override;

    [[nodiscard]] Real evaluateBoundaryFaceTotal(const assembly::AssemblyContext& ctx,
                                                 int boundary_marker) override;

    void evaluateBoundaryFacePoints(const assembly::AssemblyContext& ctx,
                                    int boundary_marker,
                                    std::span<Real> values) override;

    [[nodiscard]] Real postProcess(Real raw_value) const noexcept override
    {
        return fallback_->postProcess(raw_value);
    }

    [[nodiscard]] bool requiresSquareRoot() const noexcept override
    {
        return fallback_->requiresSquareRoot();
    }

    [[nodiscard]] bool isLinear() const noexcept override
    {
        return fallback_->isLinear();
    }

    [[nodiscard]] std::string name() const override;

private:
    void maybeCompile(const assembly::AssemblyContext& ctx);
    /// Runs the compiled cell kernel on @p ctx: its weighted total into
    /// @p total, or with @p points its value at each quadrature point.
    void runCellKernel(const assembly::AssemblyContext& ctx, Real* total, Real* points);
    /// Runs the compiled boundary-face kernel on @p ctx: returns its weighted
    /// total, or with @p points writes its value at each quadrature point.
    [[nodiscard]] Real runBoundaryFaceKernel(const assembly::AssemblyContext& ctx, int boundary_marker, Real* points);
    [[nodiscard]] bool canUseJIT() const noexcept;
    void markRuntimeFailureOnce(std::string_view where, std::string_view msg) noexcept;

    std::shared_ptr<assembly::FunctionalKernel> fallback_{};
    FormExpr integrand_{};
    Domain domain_{Domain::Cell};
    JITOptions options_{};

    std::mutex jit_mutex_{};
    std::uint32_t compiled_dim_{0u};
    bool attempted_{false};
    bool compiled_{false};
    std::string compile_message_{};

    std::shared_ptr<JITCompiler> compiler_{};
    std::uintptr_t addr_{0};

    bool warned_unavailable_{false};
    bool warned_compile_failure_{false};
    bool runtime_failed_{false};
    bool warned_runtime_failure_{false};
};

} // namespace jit
} // namespace forms
} // namespace FE
} // namespace svmp

#endif // SVMP_FE_FORMS_JIT_JIT_FUNCTIONAL_KERNEL_WRAPPER_H
