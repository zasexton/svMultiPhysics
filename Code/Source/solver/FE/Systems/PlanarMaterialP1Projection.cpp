/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialP1Projection.h"

#include "Assembly/Assembler.h"

#include <stdexcept>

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
                    std::size_t channels, int order, const PlanarMaterialSourceDensity& density, Words& small_moments)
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
            return density ? density(o.source_parent_global_id, o.source_region, x) : Real{1};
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
    const CollectiveCommunicator& comm, const PlanarMaterialSourceDensity& density)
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
                        static_cast<std::uint64_t>(static_cast<bool>(density))};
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
        local = assembleOwned(source, target, arriving, mesh, accepted, channels, order, density, small_moments);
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
    int, const CollectiveCommunicator&, const PlanarMaterialSourceDensity&)
{
    throw std::runtime_error("planar material P1 projection requires FE_ENABLE_EIGEN");
}
} // namespace svmp::FE::systems
#endif
