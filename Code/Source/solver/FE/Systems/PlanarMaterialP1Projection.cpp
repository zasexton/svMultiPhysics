/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialP1Projection.h"

#include "Assembly/Assembler.h"
#include "Assembly/CutIntegrationContext.h"
#include "Backends/Interfaces/BackendFactory.h"
#include "Core/WordDigest.h"
#include "Systems/FESystem.h"
#include "Systems/PlanarMaterialTransport.h"
#include "Systems/StageEndpointMap.h"
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
#include "Assembly/MeshAccess.h"
#include "Mesh/Core/InterfaceMesh.h"
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(FE_HAS_EIGEN)
#include <Eigen/SparseCholesky>
#include <boost/multiprecision/cpp_int.hpp>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <limits>
#include <map>

#if LDBL_MIN_EXP == DBL_MIN_EXP
#include <boost/multiprecision/cpp_bin_float.hpp>
#endif

namespace svmp::FE::systems
{
namespace
{
using Layout = dofs::PlanarMaterialP1Layout;
using Words = std::vector<std::uint64_t>;
using Point = std::array<Real, 3>;
constexpr std::size_t field_limit = 1u << 22;
constexpr std::size_t word_limit = 1u << 23;
// Keep the full exponent range of a product of two binary64 inputs during assembly.
#if LDBL_MIN_EXP == DBL_MIN_EXP
using AbsoluteMoment = boost::multiprecision::cpp_bin_float_quad;
#else
using AbsoluteMoment = long double;
#endif
const Real small_moment_factor = std::ldexp(Real{1}, std::numeric_limits<Real>::digits);

struct RegionBlock {
    Layout::Rows rows;
    long double expected_area;
    long double covered_area{};
    std::array<long double, 9> mass{};
    std::vector<AbsoluteMoment> rhs;
    std::vector<Real> datum;
    std::vector<long double> relative_rhs;
};

long double parentJacobian(const assembly::IMeshAccess& mesh, MeshIndex parent)
{
    std::vector<Point> p;
    mesh.getCellCoordinates(parent, p);
    if (p.size() != 3)
        throw std::invalid_argument("planar history requires Triangle3 parent coordinates");
    // Match the cut builder's exact physical determinant even for slanted,
    // nearly collinear background vertices.
    using R = boost::multiprecision::cpp_rational;
    return abs((R(p[1][0]) - p[0][0]) * (R(p[2][1]) - p[0][1]) -
               (R(p[2][0]) - p[0][0]) * (R(p[1][1]) - p[0][1])).convert_to<long double>();
}

void checkChart(const interfaces::PlanarTriangleCoordinates& chart)
{
    constexpr Real eps = 8 * std::numeric_limits<Real>::epsilon();
    for (const auto& x : chart)
        if (!std::isfinite(x[0]) || !std::isfinite(x[1]) || x[2] != 0 ||
            x[0] < -eps || x[1] < -eps || x[0] + x[1] > 1 + eps)
            throw std::invalid_argument("invalid material projection parent chart");
}

Words assembleOwned(const Layout& source, const Layout& target, const interfaces::PlanarMaterialCut& cut,
                    const assembly::IMeshAccess& mesh, std::span<const Real> accepted,
                    std::size_t channels, int order, const PlanarMaterialSourceWeight& weight, Words& small_moments)
{
    cut.validateRegisteredOverlaps();
    const auto& request = cut.domain.request();
    if (mesh.revisionTrackingAvailable() &&
        (request.mesh_geometry_revision != mesh.geometryRevision() ||
         request.mesh_topology_revision != mesh.topologyRevision() ||
         request.ownership_revision != mesh.ownershipRevision()))
        throw std::invalid_argument("stale material projection mesh revision");
    // One packed mass and RHS block per owned active region, independently of
    // the number of contributing source pieces.
    const auto stride = 12 + 7 * channels;
    std::map<std::pair<MeshIndex, std::uint64_t>, RegionBlock> blocks;
    for (const auto& r : cut.domain.volumeRegions()) {
        if (r.side != geometry::CutIntegrationSide::Negative || !r.active())
            continue;
        if (r.parent_cell < 0 || r.parent_cell >= mesh.numCells() ||
            mesh.getCellGlobalId(r.parent_cell) != r.parent_cell_global_id ||
            mesh.getCellOwnerRank(r.parent_cell) != r.owner_rank)
            throw std::invalid_argument("invalid material projection target region");
        if (!mesh.isOwnedCell(r.parent_cell))
            continue;
        if (blocks.size() >= word_limit / stride)
            throw std::length_error("replicated material projection exceeds owner record limit");
        const auto rows = target.volumeRows(r.parent_cell_global_id, r.stable_id);
        RegionBlock block{rows,
                          r.measure * parentJacobian(mesh, r.parent_cell),
                          0,
                          {},
                          std::vector<AbsoluteMoment>(3 * channels),
                          {},
                          std::vector<long double>(3 * channels)};
        if (!blocks.emplace(std::pair{r.parent_cell, r.stable_id}, std::move(block)).second)
            throw std::invalid_argument("duplicate material projection target region");
    }
    for (const auto& o : cut.overlaps) {
        auto& b = blocks.at({o.target_parent, o.target_region});
        const auto& old_rows = source.ownerVolumeRows(o.source_parent_global_id, o.source_region);
        if (b.datum.empty()) {
            const auto sample = accepted.subspan(static_cast<std::size_t>(old_rows[0]) * channels, channels);
            b.datum.assign(sample.begin(), sample.end());
        }
        if (!std::isfinite(o.jacobian) || o.jacobian <= 0)
            throw std::invalid_argument("invalid material projection Jacobian");
        checkChart(o.source_coordinates);
        checkChart(o.target_coordinates);
        const auto transfer = interfaces::planarMaterialP1Transfer(o, order, [&](const Point& x) {
            return weight ? weight(o.source_parent_global_id, o.source_region, x) : Real{1};
        });
        b.covered_area += static_cast<long double>(o.source_measure) * o.jacobian;
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j) {
                b.mass[3 * i + j] += transfer.receiving_mass[3 * i + j];
                const long double coupling = transfer.source_coupling[3 * i + j];
                const auto start = static_cast<std::size_t>(old_rows[j]) * channels;
                for (std::size_t k = 0; k < channels; ++k) {
                    b.rhs[i * channels + k] += static_cast<AbsoluteMoment>(coupling) * accepted[start + k];
                    const long double difference = static_cast<long double>(accepted[start + k]) - b.datum[k];
                    b.relative_rhs[i * channels + k] += coupling * difference;
                }
            }
    }
    Words words;
    words.reserve(stride * blocks.size());
    const auto append_value = [&](const auto& value) {
        const auto v = static_cast<Real>(value);
        if (!std::isfinite(v) || (v == 0 && value != 0))
            throw std::runtime_error("material projection integral exceeds representable range");
        words.push_back(std::bit_cast<std::uint64_t>(v));
    };
    for (const auto& [id, b] : blocks) {
        if (!(b.expected_area > 0 && b.covered_area > 0) ||
            std::abs(b.expected_area - b.covered_area) >
                64 * std::numeric_limits<Real>::epsilon() * b.expected_area)
            throw std::invalid_argument("material projection overlaps do not cover the receiving region");
        for (auto row : b.rows)
            words.push_back(static_cast<std::uint64_t>(row));
        for (const auto v : b.mass)
            append_value(v);
        for (std::size_t i = 0; i < b.rhs.size(); ++i) {
            const auto& value = b.rhs[i];
            if (std::fpclassify(static_cast<Real>(value)) != FP_SUBNORMAL) {
                append_value(value);
                continue;
            }
            // A subnormal absolute moment can lose most of its significand in
            // transit. Send it in power-of-two units until the row is equilibrated.
            if (stride * blocks.size() + small_moments.size() + 2 > word_limit)
                throw std::length_error("replicated material projection exceeds owner record limit");
            words.push_back(std::bit_cast<std::uint64_t>(Real{0}));
            small_moments.push_back(static_cast<std::uint64_t>(b.rows[i / channels]) * channels + i % channels);
            const auto normalized = static_cast<Real>(value * small_moment_factor);
            small_moments.push_back(std::bit_cast<std::uint64_t>(normalized));
        }
        for (const auto v : b.datum)
            append_value(v);
        for (const auto v : b.relative_rhs)
            append_value(v);
    }
    return words;
}

std::vector<Real> solve(std::span<const std::uint64_t> records, int rows, int channels,
                        std::span<const std::uint64_t> small_moments)
{
    if (rows == 0)
        return {};
    using Matrix = Eigen::SparseMatrix<Real>;
    using Fields = Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Fields rhs = Fields::Zero(rows, channels), relative_rhs = Fields::Zero(rows, channels);
    Fields datum = Fields::Zero(rows, channels);
    std::vector<bool> assigned(static_cast<std::size_t>(rows), false);
    std::vector<Eigen::Triplet<Real>> entries;
    const auto count = static_cast<std::size_t>(channels);
    const auto datum_offset = 12 + 3 * count, relative_offset = datum_offset + count;
    const auto stride = relative_offset + 3 * count;
    // Choose a receiving FE field as the origin of the solve. Every row in
    // a uniformly translating part then has the same origin, even across
    // owners. Partition of unity gives an exactly zero correction there.
    for (std::size_t offset = 0; offset < records.size(); offset += stride) {
        const auto b = records.subspan(offset, stride);
        for (const auto word : b.first(3)) {
            const auto row = static_cast<std::size_t>(word);
            if (!assigned[row]) {
                for (std::size_t k = 0; k < count; ++k)
                    datum(static_cast<int>(row), static_cast<int>(k)) =
                        std::bit_cast<Real>(b[datum_offset + k]);
                assigned[row] = true;
            }
        }
    }
    entries.reserve(9 * (records.size() / stride));
    for (std::size_t offset = 0; offset < records.size(); offset += stride) {
        const auto b = records.subspan(offset, stride);
        for (std::size_t i = 0; i < 3; ++i) {
            const auto row = static_cast<int>(b[i]);
            for (std::size_t j = 0; j < 3; ++j)
                entries.emplace_back(row, static_cast<int>(b[j]), std::bit_cast<Real>(b[3 + 3 * i + j]));
            for (std::size_t k = 0; k < count; ++k) {
                const auto channel = static_cast<int>(k);
                rhs(row, channel) += std::bit_cast<Real>(b[12 + i * count + k]);
                const long double local_datum = std::bit_cast<Real>(b[datum_offset + k]);
                long double increment = std::bit_cast<Real>(b[relative_offset + i * count + k]);
                for (std::size_t j = 0; j < 3; ++j)
                    increment += std::bit_cast<Real>(b[3 + 3 * i + j]) *
                                 (local_datum - datum(static_cast<int>(b[j]), channel));
                relative_rhs(row, channel) += static_cast<Real>(increment);
            }
        }
    }
    Matrix mass(rows, rows);
    mass.setFromTriplets(entries.begin(), entries.end());
    const Eigen::VectorXd scale = mass.diagonal().cwiseSqrt();
    if (!scale.allFinite() || scale.minCoeff() <= 0)
        throw std::runtime_error("material projection has an unsupported receiving row");
    for (int col = 0; col < rows; ++col) {
        for (Matrix::InnerIterator it(mass, col); it; ++it) {
            const auto normalized = static_cast<long double>(it.value()) / scale[it.row()] / scale[col];
            it.valueRef() = static_cast<Real>(normalized);
        }
        rhs.row(col) /= scale[col];
        relative_rhs.row(col) /= scale[col];
    }
    // Retain independent absolute source moments through equilibration. An
    // absolute moment can remain subnormal even after diagonal scaling.
    struct SmallRow {
        boost::multiprecision::cpp_rational source{};
        AbsoluteMoment rhs{};
        AbsoluteMoment defect{};
        AbsoluteMoment magnitude{};
    };
    std::map<int, std::map<int, SmallRow>> small_rows;
    for (std::size_t i = 0; i < small_moments.size(); i += 2) {
        const auto row = static_cast<int>(small_moments[i] / count);
        const auto channel = static_cast<int>(small_moments[i] % count);
        small_rows[channel][row].source += std::bit_cast<Real>(small_moments[i + 1]);
    }
    if (!small_rows.empty()) {
        for (auto& [channel, group] : small_rows)
            for (auto& [row, entry] : group)
                entry.source /= small_moment_factor;
        // Ordinary contributions can cancel across owners. Accumulate both
        // packet parts exactly so that order cannot erase a smaller remainder.
        for (std::size_t offset = 0; offset < records.size(); offset += stride) {
            const auto block = records.subspan(offset, stride);
            for (auto& [channel, group] : small_rows)
                for (std::size_t i = 0; i < 3; ++i) {
                    auto row = group.find(static_cast<int>(block[i]));
                    if (row != group.end())
                        row->second.source += std::bit_cast<Real>(block[12 + i * count + channel]);
                }
        }
        for (auto& [channel, group] : small_rows)
            for (auto& [row, entry] : group) {
                entry.source /= scale[row];
                entry.rhs = entry.source.convert_to<AbsoluteMoment>();
                rhs(row, channel) = static_cast<Real>(entry.rhs);
            }
    }
    Eigen::SimplicialLDLT<Matrix> factor;
    factor.compute(mass);
    if (factor.info() != Eigen::Success || !factor.vectorD().allFinite() ||
        factor.vectorD().minCoeff() <= 64 * std::numeric_limits<Real>::epsilon())
        throw std::runtime_error("material projection has a numerically singular equilibrated mass matrix");
    Fields result = factor.solve(relative_rhs);
    if (!result.allFinite() || !rhs.allFinite())
        throw std::runtime_error("nonfinite material projection solution");
    for (int row = 0; row < rows; ++row)
        result.row(row) /= scale[row];
    result += datum;
    if (!result.allFinite())
        throw std::runtime_error("material projection coefficients exceed representable range");
    // Check the returned coefficients in the scaled equations. Componentwise
    // backward error prevents a large neighboring row or field from hiding
    // excessive residual on a small support.
    const auto failedRows = [&](int k, const Eigen::VectorXd& scaled) {
        const Eigen::VectorXd residual = (mass * scaled - rhs.col(k)).cwiseAbs();
        const Eigen::VectorXd magnitude = mass.cwiseAbs() * scaled.cwiseAbs() + rhs.col(k).cwiseAbs();
        if (!residual.allFinite() || !magnitude.allFinite())
            throw std::runtime_error("material projection weighted residual exceeds tolerance");
        auto failed = (residual.array() > 1e-11 * magnitude.array()).eval();
        const auto field = small_rows.find(k);
        if (field == small_rows.end())
            return failed;
        // Evaluate the same absolute row test in the exponent range of the
        // source integral. Both the coefficient scaling and the tolerance can
        // otherwise lose significant bits before the comparison.
        using std::abs;
        using std::isfinite;
        for (auto& [row, entry] : field->second) {
            entry.defect = entry.rhs;
            entry.magnitude = abs(entry.rhs);
        }
        for (int col = 0; col < rows; ++col) {
            const AbsoluteMoment value = static_cast<AbsoluteMoment>(result(col, k)) * scale[col];
            for (Matrix::InnerIterator it(mass, col); it; ++it) {
                auto row = field->second.find(static_cast<int>(it.row()));
                if (row != field->second.end()) {
                    const AbsoluteMoment term = it.value() * value;
                    row->second.defect -= term;
                    row->second.magnitude += abs(term);
                }
            }
        }
        for (const auto& [row, entry] : field->second) {
            if (!isfinite(entry.defect) || !isfinite(entry.magnitude))
                throw std::runtime_error("material projection weighted residual exceeds tolerance");
            failed[row] = abs(entry.defect) > 1e-11 * entry.magnitude;
        }
        return failed;
    };
    for (int k = 0; k < channels; ++k) {
        const Eigen::VectorXd scaled = result.col(k).cwiseProduct(scale);
        const auto failed = failedRows(k, scaled);
        if (!failed.any())
            continue;

        // Restoring the local datum can expose cancellation in a small absolute
        // moment. Refine against the stored absolute RHS only on failed rows.
        Eigen::Matrix<long double, Eigen::Dynamic, 1> defect = failed.select(rhs.col(k), 0.).cast<long double>();
        for (int col = 0; col < rows; ++col)
            for (Matrix::InnerIterator it(mass, col); it; ++it)
                if (failed[it.row()])
                    defect[it.row()] -= static_cast<long double>(it.value()) * scaled[col];
        Eigen::VectorXd correction_rhs = defect.cast<Real>();
        if (const auto field = small_rows.find(k); field != small_rows.end())
            for (const auto& [row, entry] : field->second)
                if (failed[row]) {
                    correction_rhs[row] = static_cast<Real>(entry.defect);
                    if (correction_rhs[row] == 0 || !std::isfinite(correction_rhs[row]))
                        throw std::range_error("material projection correction exceeds representable range");
                }
        const Eigen::VectorXd update = factor.solve(correction_rhs).cwiseQuotient(scale);
        if (!update.allFinite())
            throw std::runtime_error("material projection correction exceeds representable range");
        for (int row = 0; row < rows; ++row)
            if (update[row] != 0)
                result(row, k) += update[row];

        // The solve can change neighboring coefficients. Apply the original
        // componentwise test to every row of the returned field again.
        if (failedRows(k, result.col(k).cwiseProduct(scale)).any())
            throw std::runtime_error("material projection weighted residual exceeds tolerance");
    }
    return {result.data(), result.data() + result.size()};
}
} // namespace

std::vector<Real> projectPlanarMaterialP1(const Layout& source, const Layout& target,
    const interfaces::PlanarMaterialCut& arriving, const assembly::IMeshAccess& mesh,
    std::span<const Real> accepted, std::size_t channels, int order,
    const CollectiveCommunicator& comm, const PlanarMaterialSourceWeight& weight)
{
    Words identity, local, small_moments;
    std::exception_ptr failure;
    try {
        if (mesh.parallelRank() != comm.rank() || mesh.parallelSize() != comm.size())
            throw std::invalid_argument("material projection mesh and communicator disagree");
        if (!channels || channels > field_limit || order < 2 ||
            order > interfaces::kMaximumSimplexSubdivisionCutVolumeOrder)
            throw std::invalid_argument("invalid material projection channel count or quadrature order");
        const auto old_rows = static_cast<std::size_t>(source.numRows());
        const auto new_rows = static_cast<std::size_t>(target.numRows());
        if (std::max(old_rows, new_rows) > field_limit / channels)
            throw std::length_error("replicated material projection exceeds field size limit");
        if (accepted.size() != old_rows * channels)
            throw std::invalid_argument("material projection input shape disagrees with source layout");
        if (comm.isParallel()) {
            identity = {old_rows, new_rows, channels, static_cast<std::uint64_t>(order),
                        static_cast<std::uint64_t>(static_cast<bool>(weight))};
            identity.reserve(identity.size() + accepted.size());
        }
        for (auto v : accepted) {
            if (!std::isfinite(v))
                throw std::invalid_argument("nonfinite accepted material coefficient");
            if (comm.isParallel())
                identity.push_back(std::bit_cast<std::uint64_t>(v == 0 ? Real{0} : v));
        }
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "material projection input");
    if (!collectiveCanonicalWordsAgree(identity, comm, "replicated material projection fields"))
        throw std::invalid_argument("material projection inputs differ between ranks");
    try {
        local = assembleOwned(source, target, arriving, mesh, accepted, channels, order, weight, small_moments);
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "material projection overlap integration");
    const auto total_words = collectiveSumSize(local.size() + small_moments.size(), comm);
    if (total_words > word_limit)
        throw std::length_error("replicated material projection exceeds global owner record limit");
    const auto records = comm.isParallel() ? collectiveGatherWords(local, comm, "material projection records")
                                           : std::move(local);
    if (comm.isParallel() && records.size() < total_words)
        small_moments = collectiveGatherWords(small_moments, comm, "material projection small moments");
    std::vector<Real> result;
    try {
        result = solve(records, static_cast<int>(target.numRows()), static_cast<int>(channels), small_moments);
    } catch (...) {
        failure = std::current_exception();
    }
    requireCollectivePhasePreparation(failure, comm, "material projection solve");
    return result;
}
} // namespace svmp::FE::systems
#else
namespace svmp::FE::systems
{
std::vector<Real> projectPlanarMaterialP1(const dofs::PlanarMaterialP1Layout&, const dofs::PlanarMaterialP1Layout&,
    const interfaces::PlanarMaterialCut&, const assembly::IMeshAccess&, std::span<const Real>, std::size_t,
    int, const CollectiveCommunicator&, const PlanarMaterialSourceWeight&)
{
    throw std::runtime_error("planar material P1 projection requires FE_ENABLE_EIGEN");
}
} // namespace svmp::FE::systems
#endif

namespace svmp::FE::systems
{
namespace
{
using Layout = dofs::PlanarMaterialP1Layout;
using Fields = std::vector<PlanarMaterialRestrictedField>;
constexpr auto no_entity = std::numeric_limits<std::uint64_t>::max();

std::size_t componentCount(const Fields& fields)
{
    std::size_t width = 0;
    for (const auto& field : fields)
        width += static_cast<std::size_t>(field.components);
    return width;
}

std::vector<GlobalIndex> unassigned(std::size_t width)
{
    return std::vector<GlobalIndex>(width, INVALID_GLOBAL_INDEX);
}

// The receiving vectors must be created on the system's communicator.
void requireReceivingCommunicator(const backends::BackendFactory& factory, const CollectiveCommunicator& comm,
                                  std::string_view refusal)
{
#if FE_HAS_MPI
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    if (initialized) MPI_Finalized(&finalized);
    if (initialized && !finalized) {
        int relation = MPI_UNEQUAL;
        const auto backend = factory.vectorCommunicator();
        if (backend != MPI_COMM_NULL)
            MPI_Comm_compare(comm.native(), backend, &relation);
        if (relation != MPI_IDENT && relation != MPI_CONGRUENT)
            throw std::invalid_argument(std::string(refusal));
    }
#else
    (void)factory;
    (void)comm;
    (void)refusal;
#endif
}
} // namespace

std::vector<std::vector<GlobalIndex>> planarMaterialRestrictedRows(const FESystem& system,
                                                                   const PlanarMaterialRegion& region,
                                                                   const Layout& layout,
                                                                   const interfaces::PlanarMaterialCut& cut,
                                                                   const CollectiveCommunicator& comm,
                                                                   bool require_restricted)
{
    const auto& texts = region.texts.slots;
    const auto& fields = region.fields;
    const auto width = componentCount(fields);
    std::vector<std::vector<GlobalIndex>> local, result;
    std::vector<std::uint64_t> owned;
    bool restricted = false;
    runCollectivePreparation(comm, texts.rows_label, [&] {
        bool distinct = !fields.empty();
        for (std::size_t i = 0; i < fields.size(); ++i)
            for (std::size_t j = 0; j < i; ++j)
                distinct = distinct && fields[i].field != fields[j].field;
        if (!system.isSetup() || !distinct)
            throw std::invalid_argument(std::string(texts.rows_system));
        const auto* endpoints = system.findAttachment<EndpointAlgebraicFields>();
        if (!endpoints || std::any_of(fields.begin(), fields.end(), [&](const auto& field) {
                return field.field != region.transport_field && !endpoints->algebraic_fields.contains(field.field);
            }))
            throw std::invalid_argument(std::string(texts.rows_endpoint));
        std::vector<const dofs::DofMap*> nodal;
        for (const auto& field : fields)
            nodal.push_back(&planarMaterialFieldCellMap(system, field.field, field.components,
                                                        region.texts.field_family));
        const auto* context = system.cutIntegrationContext();
        const auto* maps = context ? context->fieldDofMaps().get() : nullptr;
        restricted = maps && maps->contains(nodal.front());
        bool supported = !require_restricted || restricted;
        for (std::size_t f = 0; f < fields.size(); ++f) {
            const auto count = static_cast<GlobalIndex>(fields[f].components);
            supported = supported && restricted == (maps && maps->contains(nodal[f])) &&
                        (!restricted || (nodal[f]->getNumDofs() % count == 0 &&
                                         nodal[f]->getNumDofs() / count == layout.numRows()));
        }
        if (!supported)
            throw std::invalid_argument(std::string(texts.rows_support));

        const auto& mesh = system.meshAccess();
        std::vector<GlobalIndex> offsets;
        for (const auto& field : fields)
            offsets.push_back(system.fieldDofOffset(field.field));
        local.assign(static_cast<std::size_t>(layout.numRows()), unassigned(width));
        result = local;
        for (const auto& volume : cut.domain.volumeRegions()) {
            if (volume.side != geometry::CutIntegrationSide::Negative || !volume.active() ||
                volume.owner_rank != comm.rank())
                continue;
            const auto cell = volume.parent_cell;
            const auto parent = volume.parent_cell_global_id;
            if (cell < 0 || cell >= mesh.numCells() || mesh.getCellGlobalId(cell) != parent ||
                mesh.getCellOwnerRank(cell) != comm.rank())
                throw std::invalid_argument(std::string(texts.rows_parent));
            const auto& rows = layout.ownerVolumeRows(parent, volume.stable_id);
            std::vector<std::span<const GlobalIndex>> dofs;
            for (const auto* map : nodal)
                dofs.push_back((restricted ? maps->select(map, volume.stable_id) : map)->getCellDofs(cell));
            for (std::size_t f = 0; f < fields.size(); ++f)
                if (dofs[f].size() != 3u * static_cast<std::size_t>(fields[f].components))
                    throw std::invalid_argument(std::string(texts.rows_cell_map));
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto row = rows[i];
                std::vector<GlobalIndex> fe;
                fe.reserve(width);
                for (std::size_t f = 0; f < fields.size(); ++f)
                    for (std::size_t c = 0; c < static_cast<std::size_t>(fields[f].components); ++c)
                        fe.push_back(offsets[f] + dofs[f][i + 3 * c]);
                auto& entry = local.at(static_cast<std::size_t>(row));
                if (entry != unassigned(width) && entry != fe)
                    throw std::invalid_argument("inconsistent FE coefficients for a shared material support");
                entry = fe;
                const auto& key = layout.key(row);
                if (key.anchor_parent_global_id == parent && key.anchor_region_index == volume.local_region_index) {
                    if (layout.owner(row) != comm.rank())
                        throw std::invalid_argument("material history anchor does not match its canonical owner");
                    owned.push_back(static_cast<std::uint64_t>(row));
                    for (const auto coefficient : fe)
                        owned.push_back(static_cast<std::uint64_t>(coefficient));
                }
            }
        }
    });
    const auto records = collectiveGatherWords(owned, comm, texts.rows_gather_label);
    runCollectivePreparation(comm, texts.rows_check_label, [&] {
        const auto n = static_cast<std::uint64_t>(system.dofHandler().getNumDofs());
        const auto record = 1 + width;
        if (records.size() % record != 0)
            throw std::invalid_argument(std::string(texts.rows_record));
        for (std::size_t i = 0; i < records.size(); i += record) {
            auto& row = result.at(records[i]);
            if (row != unassigned(width) ||
                std::any_of(records.begin() + static_cast<std::ptrdiff_t>(i + 1),
                            records.begin() + static_cast<std::ptrdiff_t>(i + record),
                            [n](std::uint64_t coefficient) { return coefficient >= n; }))
                throw std::invalid_argument(std::string(texts.rows_owner));
            for (std::size_t c = 0; c < width; ++c)
                row[c] = static_cast<GlobalIndex>(records[i + 1 + c]);
        }
        std::vector<bool> used;
        if (restricted)
            used.resize(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < result.size(); ++i) {
            if (result[i] == unassigned(width) || (local[i] != unassigned(width) && local[i] != result[i]))
                throw std::invalid_argument(std::string(texts.rows_missing));
            if (restricted) {
                for (const auto row : result[i]) {
                    if (used[static_cast<std::size_t>(row)])
                        throw std::invalid_argument("restricted material supports alias an FE row");
                    used[static_cast<std::size_t>(row)] = true;
                }
            }
        }
    });
    return result;
}

PlanarMaterialBackgroundRows planarMaterialBackgroundRowKeys(const FESystem& system,
                                                             const PlanarMaterialRegion& region,
                                                             const CollectiveCommunicator& comm)
{
    const auto& texts = region.texts.slots;
    std::vector<std::uint64_t> local;
    std::vector<std::optional<PlanarMaterialBackgroundKey>> keys;
    GlobalIndex expected = 0;
    runCollectivePreparation(comm, texts.background_label, [&] {
        const auto& fields = system.fieldMap();
        const auto n = system.dofHandler().getNumDofs();
        const auto& mesh = system.meshAccess();
        keys.resize(static_cast<std::size_t>(n));
        for (std::size_t f = 0; f < fields.numFields(); ++f) {
            const auto field = system.findFieldByName(fields.getField(f).name);
            if (std::any_of(region.fields.begin(), region.fields.end(),
                            [field](const auto& restricted) { return restricted.field == field; }))
                continue;
            const auto [first, last] = fields.getFieldDofRange(f);
            expected += last - first;
            const auto& record = system.fieldRecord(field);
            if (record.scope == FieldScope::Global) {
                for (auto row = first; row < last; ++row)
                    keys.at(static_cast<std::size_t>(row)) = PlanarMaterialBackgroundKey{
                        static_cast<std::uint64_t>(field), no_entity, static_cast<std::uint64_t>(row - first)};
                continue;
            }

            const auto& handler = system.fieldDofHandler(field);
            const auto recordIncidence = [&](GlobalIndex cell, std::uint64_t entity, std::uint64_t v0 = 0,
                                             std::uint64_t v1 = 0) {
                const auto dofs = handler.getCellDofs(cell);
                for (std::size_t i = 0; i < dofs.size(); ++i) {
                    const auto row = fields.fieldToGlobal(f, dofs[i]);
                    auto& key = keys.at(static_cast<std::size_t>(row));
                    const PlanarMaterialBackgroundKey incident{static_cast<std::uint64_t>(field), entity, i, v0, v1};
                    if (!key || incident < *key)
                        key = incident;
                }
            };
            if (record.scope == FieldScope::VolumeCell) {
                mesh.forEachOwnedCell([&](GlobalIndex cell) {
                    recordIncidence(cell, static_cast<std::uint64_t>(mesh.getCellGlobalId(cell)));
                });
                continue;
            }

#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
            const auto& interface = system.interfaceMesh(record.interface_marker);
            if (static_cast<GlobalIndex>(interface.n_faces()) != handler.getDofMap().getNumCells())
                throw std::invalid_argument("unchanged interface history has an invalid face DOF map");
            for (std::size_t face_index = 0; face_index < interface.n_faces(); ++face_index) {
                const auto face = static_cast<svmp::index_t>(face_index);
                const auto minus = interface.volume_cell_minus(face);
                const auto parent = minus != svmp::INVALID_INDEX ? minus : interface.volume_cell_plus(face);
                if (parent < 0 || parent >= mesh.numCells())
                    throw std::invalid_argument("unchanged interface history has no incident parent");
                if (mesh.getCellOwnerRank(parent) != comm.rank())
                    continue;
                const auto [vertices, count] = interface.face_vertices_span(face);
                if (count != 2)
                    throw std::invalid_argument(std::string(texts.background_edge));
                recordIncidence(face, static_cast<std::uint64_t>(interface.face_gids()[face_index]),
                                static_cast<std::uint64_t>(interface.vertex_gids().at(static_cast<std::size_t>(vertices[0]))),
                                static_cast<std::uint64_t>(interface.vertex_gids().at(static_cast<std::size_t>(vertices[1]))));
            }
#else
            throw std::invalid_argument("unchanged interface history requires native mesh support");
#endif
        }
        expected += n - fields.totalDofs();
        for (auto row = fields.totalDofs(); row < n; ++row)
            keys.at(static_cast<std::size_t>(row)) =
                PlanarMaterialBackgroundKey{no_entity, no_entity, static_cast<std::uint64_t>(row - fields.totalDofs())};
        for (std::size_t row = 0; row < keys.size(); ++row) {
            if (!keys[row])
                continue;
            local.push_back(row);
            local.insert(local.end(), keys[row]->begin(), keys[row]->end());
        }
    });

    const auto records = collectiveGatherWords(local, comm, texts.background_gather_label);
    PlanarMaterialBackgroundRows rows;
    runCollectivePreparation(comm, texts.background_check_label, [&] {
        keys.assign(keys.size(), std::nullopt);
        constexpr auto record_size = 1 + std::tuple_size_v<PlanarMaterialBackgroundKey>;
        if (records.size() % record_size != 0)
            throw std::invalid_argument(std::string(texts.background_record));
        for (std::size_t i = 0; i < records.size(); i += record_size) {
            auto& key = keys.at(records[i]);
            PlanarMaterialBackgroundKey incident{};
            std::copy_n(records.data() + i + 1, incident.size(), incident.begin());
            if (!key || incident < *key)
                key = incident;
        }
        for (std::size_t row = 0; row < keys.size(); ++row)
            if (keys[row] && !rows.emplace(*keys[row], static_cast<GlobalIndex>(row)).second)
                throw std::invalid_argument(std::string(texts.background_slot));
        if (rows.size() != static_cast<std::size_t>(expected))
            throw std::invalid_argument(std::string(texts.background_incidence));
    });
    return rows;
}

PersistentRowIdentity planarMaterialHistoryRowIdentity(const FESystem& system, const PlanarMaterialRegion& region,
                                                       const Layout& layout, const interfaces::PlanarMaterialCut& cut)
{
    PersistentRowIdentity identity;
    for (const auto& field : region.fields)
        identity.restricted_fields.emplace_back(field.field, field.field != region.transport_field);
    identity.support = [&system, &region, &layout, &cut]() -> std::vector<std::uint64_t> {
        const auto comm = activeCollectiveCommunicator(system);
#if defined(SVMP_FE_WITH_MESH) && SVMP_FE_WITH_MESH
        const assembly::MeshAccess* mesh{};
        runCollectivePreparation(comm, region.texts.slots.support_label, [&] {
            mesh = dynamic_cast<const assembly::MeshAccess*>(&system.meshAccess());
            const auto* context = system.cutIntegrationContext();
            if (!mesh || !system.isSetup() || !layout.matchesCut(cut) || !context ||
                std::none_of(context->levelSetGeometrySnapshots().begin(), context->levelSetGeometrySnapshots().end(),
                             [&](const auto& snapshot) {
                                 return snapshot && cut.matchesTrajectoryDomain(snapshot->interfaceDomain());
                             }))
                throw std::invalid_argument("material restart requires the system's accepted native cut and layout");
        });
        // The checkpoint words already bind the whole fixed mesh (inactive parents
        // included), the domain, the revisions and the owners' trajectories.
        return std::vector<std::uint64_t>{packPlanarMaterialCheckpoint(cut, *mesh, comm).back()};
#else
        (void)comm;
        (void)layout;
        (void)cut;
        throw std::invalid_argument(std::string(region.texts.slots.support_mesh));
#endif
    };
    identity.restricted_rows = [&system, &region, &layout, &cut] {
        const auto rows =
            planarMaterialRestrictedRows(system, region, layout, cut, activeCollectiveCommunicator(system), true);
        // Material rows are ordered by (vertex, anchor parent, anchor region).
        PersistentRowKeys keyed;
        keyed.reserve(rows.size());
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto& key = layout.key(static_cast<GlobalIndex>(row));
            keyed.emplace_back(std::vector<std::uint64_t>{static_cast<std::uint64_t>(key.vertex_global_id),
                                                          static_cast<std::uint64_t>(key.anchor_parent_global_id),
                                                          static_cast<std::uint64_t>(key.anchor_region_index)},
                               rows[row]);
        }
        return keyed;
    };
    identity.other_rows = [&system, &region] {
        PersistentRowKeys keyed;
        for (const auto& [key, row] : planarMaterialBackgroundRowKeys(system, region, activeCollectiveCommunicator(system)))
            keyed.emplace_back(std::vector<std::uint64_t>(key.begin(), key.end()), std::vector<GlobalIndex>{row});
        return keyed;
    };
    return identity;
}

struct PlanarMaterialSlotSnapshot::Data {
    PlanarMaterialRegion region;
    std::vector<std::string> names;
    std::vector<std::uint64_t> metadata, source_layout;
    PlanarMaterialHistoryClock clock;
    std::vector<Real> coefficients;
    PlanarMaterialBackgroundRows background;
    std::vector<std::vector<Real>> solutions;
    std::vector<Real> rate, second_rate;
    bool has_rate{false};
    // Per field: its first channel within a row's material values and, for a
    // field that carries a rate, its first rate channel (else no rate).
    std::vector<std::size_t> offsets;
    std::vector<std::optional<std::size_t>> rate_offsets;
    std::size_t width{}, rate_width{};

    void describeChannels(const EndpointAlgebraicFields& endpoints)
    {
        for (const auto& field : region.fields) {
            offsets.push_back(width);
            width += static_cast<std::size_t>(field.components);
            if (endpoints.algebraic_fields.contains(field.field)) {
                rate_offsets.emplace_back();
            } else {
                rate_offsets.emplace_back(rate_width);
                rate_width += static_cast<std::size_t>(field.components);
            }
        }
    }

    // Material values of every slot of a row, then the carried rates.
    [[nodiscard]] std::size_t rateOffset() const { return width * solutions.size(); }
    [[nodiscard]] std::size_t channels() const { return rateOffset() + (has_rate ? rate_width : 0); }

    [[nodiscard]] std::vector<std::uint64_t> receivingWords() const
    {
        auto words = metadata;
        words.insert(words.end(), source_layout.begin(), source_layout.end());
        words.push_back(coefficients.size());
        for (const auto value : coefficients)
            appendCanonicalReal(words, value);
        words.push_back(background.size());
        for (const auto& [key, row] : background) {
            words.insert(words.end(), key.begin(), key.end());
            for (const auto& slot : solutions)
                appendCanonicalReal(words, slot.at(static_cast<std::size_t>(row)));
            if (has_rate) {
                appendCanonicalReal(words, rate.at(static_cast<std::size_t>(row)));
                appendCanonicalReal(words, second_rate.at(static_cast<std::size_t>(row)));
            }
        }
        return words;
    }

    [[nodiscard]] std::size_t index(std::size_t field, GlobalIndex row, LocalIndex component) const
    {
        if (field >= region.fields.size() || row < 0 ||
            static_cast<std::size_t>(row) >= coefficients.size() / channels() ||
            component >= region.fields[field].components)
            throw std::out_of_range(std::string(region.texts.slots.slot_index));
        return static_cast<std::size_t>(row) * channels() + offsets[field] + static_cast<std::size_t>(component);
    }
};

Real PlanarMaterialSlotSnapshot::value(std::size_t field_index, GlobalIndex row, LocalIndex component) const
{
    return data_->coefficients[data_->index(field_index, row, component)];
}

std::optional<Real> PlanarMaterialSlotSnapshot::rate(std::size_t field_index, GlobalIndex row,
                                                     LocalIndex component) const
{
    const auto i = data_->index(field_index, row, component) - data_->offsets[field_index];
    if (!data_->has_rate || !data_->rate_offsets[field_index])
        return std::nullopt;
    return data_->coefficients[i + data_->rateOffset() + *data_->rate_offsets[field_index]];
}

PlanarMaterialSlotSnapshot capturePlanarMaterialSlots(const FESystem& system, const PlanarMaterialHistorySlots& history,
                                                      const PlanarMaterialRegion& region, const Layout& source_layout,
                                                      const interfaces::PlanarMaterialCut& source_cut,
                                                      PlanarMaterialSourceSlot source_slot)
{
    const auto comm = activeCollectiveCommunicator(system);
    const auto& texts = region.texts.slots;
    const auto& clock = history.clock;
    const auto depth = clock.dt_history.size();
    std::shared_ptr<PlanarMaterialSlotSnapshot::Data> data;
    runCollectivePreparation(comm, texts.capture_size_label, [&] {
        const auto n = system.dofHandler().getNumDofs();
        if (depth < 2 || history.vectors.size() != 1 + depth + (history.rates ? 2u : 0u) ||
            std::any_of(history.vectors.begin(), history.vectors.end(),
                        [n](const auto* vector) { return !vector || vector->size() != n; }))
            throw std::invalid_argument(std::string(texts.capture_size));
    });
    runCollectivePreparation(comm, texts.capture_clock_label, [&] {
        const auto positive_or_unset = [](double dt) { return std::isfinite(dt) && dt >= 0; };
        const auto n = system.dofHandler().getNumDofs();
        if (clock.step_index < 0 || !std::isfinite(clock.time) || !positive_or_unset(clock.dt) ||
            !positive_or_unset(clock.dt_prev) || (clock.step_index > 0 && clock.dt_prev == 0) ||
            clock.dt_history[0] != clock.dt_prev ||
            !std::all_of(clock.dt_history.begin(), clock.dt_history.end(), positive_or_unset))
            throw std::invalid_argument(std::string(texts.capture_clock));
        data = std::make_shared<PlanarMaterialSlotSnapshot::Data>();
        data->region = region;
        for (const auto& field : region.fields)
            data->names.push_back(system.fieldRecord(field.field).name);
        data->source_layout = source_layout.canonicalVolumeWords();
        data->clock = clock;
        data->has_rate = history.rates;
        data->solutions.reserve(1 + depth);
        auto& metadata = data->metadata;
        for (const auto& field : region.fields)
            metadata.push_back(static_cast<std::uint64_t>(field.field));
        metadata.insert(metadata.end(),
                        {static_cast<std::uint64_t>(depth), static_cast<std::uint64_t>(clock.step_index),
                         static_cast<std::uint64_t>(data->has_rate), std::bit_cast<std::uint64_t>(clock.time),
                         std::bit_cast<std::uint64_t>(clock.dt), std::bit_cast<std::uint64_t>(clock.dt_prev),
                         static_cast<std::uint64_t>(n), source_cut.trajectorySourceDigest(),
                         static_cast<std::uint64_t>(source_slot)});
        for (const double dt : clock.dt_history)
            metadata.push_back(std::bit_cast<std::uint64_t>(dt));
        for (const auto& name : data->names) {
            metadata.push_back(name.size());
            for (const unsigned char character : name)
                metadata.push_back(character);
        }
    });
    if (!collectiveCanonicalWordsAgree(data->metadata, comm, texts.capture_words_label) ||
        !collectiveCanonicalWordsAgree(data->source_layout, comm, texts.capture_layout_label))
        throw std::invalid_argument(std::string(texts.capture_disagreement));

    const auto rows = planarMaterialRestrictedRows(system, region, source_layout, source_cut, comm, false);
    data->background = planarMaterialBackgroundRowKeys(system, region, comm);
    for (std::size_t k = 0; k <= depth; ++k)
        data->solutions.push_back(
            captureFeOrderedVectorCollectively(SystemStateView{.u_vector = history.vectors[k]}, comm));
    if (data->has_rate) {
        data->rate = captureFeOrderedVectorCollectively(SystemStateView{.u_vector = history.vectors[depth + 1]}, comm);
        data->second_rate =
            captureFeOrderedVectorCollectively(SystemStateView{.u_vector = history.vectors[depth + 2]}, comm);
    }
    runCollectivePreparation(comm, texts.capture_values_label, [&] {
        // The rate rule reads the declaration planarMaterialRestrictedRows checked.
        data->describeChannels(*system.findAttachment<EndpointAlgebraicFields>());
        data->coefficients.reserve(rows.size() * data->channels());
        for (const auto& row : rows) {
            for (std::size_t k = 0; k < data->solutions.size(); ++k) {
                // An accepted source seeds a new iterate from previous slot 1;
                // at a candidate endpoint the current slot already holds it.
                const auto slot = k == 0 && source_slot == PlanarMaterialSourceSlot::AcceptedEndpoint ? 1u : k;
                for (const auto coefficient : row)
                    data->coefficients.push_back(data->solutions[slot].at(static_cast<std::size_t>(coefficient)));
            }
            if (data->has_rate)
                for (std::size_t f = 0; f < region.fields.size(); ++f)
                    if (data->rate_offsets[f])
                        for (std::size_t c = 0; c < static_cast<std::size_t>(region.fields[f].components); ++c)
                            data->coefficients.push_back(
                                data->rate.at(static_cast<std::size_t>(row[data->offsets[f] + c])));
        }
        if (!std::all_of(data->coefficients.begin(), data->coefficients.end(),
                         [](Real value) { return std::isfinite(value); }))
            throw std::invalid_argument(std::string(texts.capture_values));
    });
    return PlanarMaterialSlotSnapshot(std::move(data));
}

void restorePlanarMaterialSlots(const PlanarMaterialSlotSnapshot& snapshot, const Layout& source_layout,
                                const Layout& target_layout, const interfaces::PlanarMaterialCut& arriving,
                                const FESystem& system, const backends::BackendFactory& factory,
                                const PlanarMaterialSlotAllocation& allocate, int quadrature_order,
                                const PlanarMaterialSourceWeight& weight)
{
    const auto comm = activeCollectiveCommunicator(system);
    // A moved-from snapshot holds no region, so its refusal and label are FE texts.
    const PlanarMaterialSlotTexts none{};
    const auto& texts = snapshot.data_ ? snapshot.data_->region.texts.slots : none;
    std::vector<std::uint64_t> words;
    runCollectivePreparation(comm, snapshot.data_ ? texts.restore_label : "planar material slot snapshot", [&] {
        if (!snapshot.data_)
            throw std::invalid_argument("a slot snapshot transfer requires a captured snapshot");
        const auto& source = *snapshot.data_;
        if (source_layout.canonicalVolumeWords() != source.source_layout)
            throw std::invalid_argument(std::string(texts.restore_layout));
        for (std::size_t f = 0; f < source.region.fields.size(); ++f)
            if (system.fieldRecord(source.region.fields[f].field).name != source.names[f])
                throw std::invalid_argument(std::string(texts.restore_fields));
        if (comm.isParallel())
            words = source.receivingWords();
    });
    if (!collectiveCanonicalWordsAgree(words, comm, texts.restore_words_label))
        throw std::invalid_argument(std::string(texts.restore_disagreement));

    const auto& source = *snapshot.data_;
    const auto rows = planarMaterialRestrictedRows(system, source.region, target_layout, arriving, comm, true);
    const auto background = planarMaterialBackgroundRowKeys(system, source.region, comm);
    std::vector<std::pair<GlobalIndex, GlobalIndex>> copies;
    std::vector<Real> values;
    runCollectivePreparation(comm, texts.restore_prepare_label, [&] {
        if (comm.isParallel()) requireReceivingCommunicator(factory, comm, texts.restore_communicator);
        if (source.background.size() != background.size())
            throw std::invalid_argument(std::string(texts.restore_background));
        copies.reserve(background.size());
        for (const auto& [key, row] : background)
            copies.emplace_back(row, source.background.at(key));
        values.resize(static_cast<std::size_t>(system.dofHandler().getNumDofs()));
    });

    const auto projected = projectPlanarMaterialP1(source_layout, target_layout, arriving, system.meshAccess(),
                                                   source.coefficients, source.channels(), quadrature_order, comm,
                                                   weight);
    std::vector<backends::GenericVector*> receiving;
    runCollectivePreparation(comm, texts.restore_allocate_label, [&] {
        receiving = allocate(source.clock, source.has_rate);
        if (receiving.size() != source.solutions.size() + (source.has_rate ? 2u : 0u) ||
            std::any_of(receiving.begin(), receiving.end(), [](const auto* vector) { return !vector; }))
            throw std::invalid_argument("the receiving slots do not match the snapshot's slots");
    });

    // Write one receiving slot: the other fields' rows by identity, then the
    // projected material channels at the given places of each row.
    const auto write = [&](backends::GenericVector& vector, const std::vector<Real>& old, std::size_t offset,
                           const std::vector<std::size_t>& places) {
        std::fill(values.begin(), values.end(), Real{0});
        for (const auto& [row, previous] : copies)
            values[static_cast<std::size_t>(row)] = old.at(static_cast<std::size_t>(previous));
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto first = i * source.channels() + offset;
            for (std::size_t c = 0; c < places.size(); ++c)
                values[static_cast<std::size_t>(rows[i][places[c]])] = projected[first + c];
        }
        assignFeOrderedVectorCollectively(vector, values, comm);
    };
    std::vector<std::size_t> every(source.width), carried;
    for (std::size_t c = 0; c < source.width; ++c)
        every[c] = c;
    for (std::size_t f = 0; f < source.region.fields.size(); ++f)
        if (source.rate_offsets[f])
            for (std::size_t c = 0; c < static_cast<std::size_t>(source.region.fields[f].components); ++c)
                carried.push_back(source.offsets[f] + c);
    for (std::size_t k = 0; k < source.solutions.size(); ++k)
        write(*receiving[k], source.solutions[k], source.width * k, every);
    if (source.has_rate) {
        write(*receiving[source.solutions.size()], source.rate, source.rateOffset(), carried);
        write(*receiving[source.solutions.size() + 1], source.second_rate, 0, {});
    }
}
} // namespace svmp::FE::systems
