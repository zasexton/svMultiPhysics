/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 * All Rights Reserved. See Copyright-SimVascular.txt for additional details.
 */
#include "Systems/PlanarMaterialTransport.h"
#include "Dofs/PlanarMaterialP1Layout.h"
#include "../Forms/FormsTestHelpers.h"
#include <gtest/gtest.h>

#include <cmath>
#include <string>

namespace svmp::FE::systems
{
namespace
{
using interfaces::PlanarMaterialTriangle;
using interfaces::PlanarTriangleCoordinates;

// These are disjoint branches of one source region. Only their facing edges
// are exposed. Interior triangulation edges have no interface identity.
PlanarMaterialTriangle branch(bool left, Real gap)
{
    PlanarMaterialTriangle t;
    t.source_parent_global_id = 13;
    t.source_region = 29;
    t.source_simplex = left ? 0 : 1;
    t.source_coordinates = {{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    if (left) t.departure = {{{0, 1, 0}, {0, 0, 0}, {.125, 0, 0}}};
    else t.departure = {{{-gap, 0, 0}, {-gap, 1, 0}, {-gap-.125, 0, 0}}};
    t.arrival = t.departure;
    t.interface_edges[0] = 1 + t.source_simplex;
    return t;
}

PlanarMaterialTriangle move(PlanarMaterialTriangle t, Real elapsed, Real initial, Real final)
{
    PlanarTriangleCoordinates velocity, end_velocity;
    velocity.fill({initial, 0, 0});
    end_velocity.fill({final, 0, 0});
    return t.withLinearVelocityInTime(elapsed, velocity, end_velocity);
}

TEST(PlanarMaterialSweep, AcceleratedBranchTouchesAlthoughTheEndpointChordIsStationary)
{
    const std::array t{branch(true, 1), move(branch(false, 1), 1, 4, -4)};
    ASSERT_EQ(t[1].arrival, t[1].departure);
    const auto hit = firstDistributedPlanarMaterialContact(t, 3, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_TRUE(hit->positive_span);
    EXPECT_EQ(hit->sources[0].parent, hit->sources[1].parent);
    EXPECT_EQ(hit->sources[0].region, hit->sources[1].region);
    EXPECT_NE(hit->sources[0].simplex, hit->sources[1].simplex);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{3.5, 3.5}));
    EXPECT_EQ(hit->step_elapsed, (std::array<Real, 2>{.5, .5}));
}

TEST(PlanarMaterialSweep, ContactDescriptionClassifiesTheEventAndPrintsEveryEnclosureExactly)
{
    interfaces::PlanarMaterialContact event{};
    event.positive_span = true;
    event.time = {.1, .1};
    event.step_elapsed = {.25, .25};
    event.sources = {{{13, 29, 0}, {14, 7, 2}}};
    event.bounds = {-.125, .5, 1, 2};
    const std::string rest = " between source parent 13, region 29, simplex 0 and source parent 14, region 7, "
                             "simplex 2 at time [0.10000000000000001, 0.10000000000000001], step duration "
                             "[0.25, 0.25] in swept box [-0.125, 0.5, 1, 2]";
    EXPECT_EQ(event.description(), "shared material contact" + rest);
    event.positive_span = false;
    EXPECT_EQ(event.description(), "unresolved material contact" + rest);
    // An enclosure of two adjacent Reals leaves the contact unresolved, and both bounds print in full.
    event.positive_span = true;
    event.time = {0x1.6a09e667f3bccp-2, 0x1.6a09e667f3bcdp-2};
    EXPECT_EQ(event.description(),
              "unresolved material contact between source parent 13, region 29, simplex 0 and source parent 14, "
              "region 7, simplex 2 at time [0.35355339059327373, 0.35355339059327379], step duration [0.25, 0.25] "
              "in swept box [-0.125, 0.5, 1, 2]");
    event.time = {.1, .1};
    event.step_elapsed = {.25, std::nextafter(.25, 1.)};
    EXPECT_EQ(event.description().rfind("unresolved material contact", 0), 0u);
    EXPECT_NE(event.description().find("step duration [0.25, 0.25000000000000006]"), std::string::npos);

    // A located event describes its sources, clocks and swept box.
    const std::array t{branch(true, 1), move(branch(false, 1), 1, 4, -4)};
    const auto hit = firstDistributedPlanarMaterialContact(t, 3, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_EQ(hit->description().rfind("shared material contact between source parent 13, region 29, simplex 0 and "
                                       "source parent 13, region 29, simplex 1 at time [3.5, 3.5], step duration "
                                       "[0.5, 0.5] in swept box [", 0), 0u)
        << hit->description();
}

TEST(PlanarMaterialSweep, BracketsIrrationalQuadraticContactWithAdjacentPhysicalClocks)
{
    // The gap 1/4 - 2s² vanishes at sqrt(1/8).
    const std::array t{branch(true, .25), move(branch(false, .25), 1, 0, 4)};
    const auto hit = firstDistributedPlanarMaterialContact(t, 0, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_TRUE(hit->positive_span);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{0x1.6a09e667f3bccp-2, 0x1.6a09e667f3bcdp-2}));
}

TEST(PlanarMaterialSweep, QuarticOrientationFindsTheFirstTransverseEntry)
{
    // The lower edge runs from (0,0) to (1,s²). The upper vertex
    // (s²,1/8) enters it when s⁴=1/8.
    auto a = branch(true, 0), b = branch(false, 0);
    a.departure = a.arrival = {{{0, 0, 0}, {1, -1, 0}, {1, 0, 0}}};
    b.departure = b.arrival = {{{0, .125, 0}, {.125, 1.125, 0}, {-.125, 1.125, 0}}};
    a.interface_edges = {1, 2, 3};
    b.interface_edges = {4, 5, 6};
    PlanarTriangleCoordinates acceleration{};
    acceleration[2][1] = 2;
    const std::array paths{a.withLinearVelocityInTime(1, {}, acceleration), move(b, 1, 0, 2)};
    const auto hit = firstDistributedPlanarMaterialContact(paths, 0, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_FALSE(hit->positive_span);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{0x1.306fe0a31b715p-1, 0x1.306fe0a31b716p-1}));
}

TEST(PlanarMaterialSweep, SimultaneousSpanCannotResolveAPointEnteringAtAnotherLocation)
{
    auto a = branch(true, .5), b = move(branch(false, .5), 1, 1, 1);
    auto c = a, d = a;
    c.source_simplex = 2; d.source_simplex = 3;
    c.departure = c.arrival = {{{-1, 4, 0}, {1, 4, 0}, {0, 4.5, 0}}};
    d.departure = d.arrival = {{{0, 4.5, 0}, {0, 5.5, 0}, {-.25, 4.5, 0}}};
    PlanarTriangleCoordinates down;
    down.fill({0, -1, 0});
    const std::array paths{a, b, c, d.withLinearVelocityInTime(1, down, down)};
    const auto hit = firstDistributedPlanarMaterialContact(paths, 0, 0, 1, {});
    ASSERT_TRUE(hit);
    EXPECT_FALSE(hit->positive_span);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{.5, .5}));
    EXPECT_EQ(hit->sources[0].simplex, 2);
    EXPECT_EQ(hit->sources[1].simplex, 3);
}

TEST(PlanarMaterialSweep, IndependentPointEntryAtTheProjectedSpanCannotBeHidden)
{
    auto a = branch(true,.5), b = move(branch(false,.5),1,1,1);
    auto c = a, d = a;
    c.source_simplex = 2;
    d.source_simplex = 3;
    c.departure = c.arrival = {{{-1,.5,1},{1,.5,1},{0,1,1}}};
    d.departure = d.arrival = {{{0,1,1},{0,2,1},{-.25,1,1}}};
    PlanarTriangleCoordinates down;
    down.fill({0,-1,0});
    const std::array paths{a,b,c,d.withLinearVelocityInTime(1,down,down)};
    const auto hit = firstDistributedPlanarMaterialContact(paths,0,0,1,{});
    ASSERT_TRUE(hit);
    EXPECT_FALSE(hit->positive_span);
    EXPECT_EQ(hit->sources[0].simplex,2);
    EXPECT_EQ(hit->sources[1].simplex,3);
}

TEST(PlanarMaterialSweep, PhysicalClockAndElapsedClockAreEnclosedIndependently)
{
    const Real offset = std::ldexp(1., -53);
    const Real elapsed = 2*offset;
    const std::array t{branch(true, .5), move(branch(false, .5), elapsed, 1/elapsed, 1/elapsed)};
    const auto hit = firstDistributedPlanarMaterialContact(t, 1, offset, 3*offset, {});
    ASSERT_TRUE(hit);
    EXPECT_EQ(hit->time, (std::array<Real, 2>{1+elapsed, 1+elapsed}));
    EXPECT_EQ(hit->step_elapsed, (std::array<Real, 2>{elapsed, elapsed}));
}

TEST(PlanarMaterialSweep, ExistingSeamAndSeparatingBranchesLeaveTheStepAdmissible)
{
    const std::array seam{branch(true, 0), branch(false, 0)};
    EXPECT_FALSE(firstDistributedPlanarMaterialContact(seam, 0, 0, 1, {}));
    const std::array separate{seam[0], move(seam[1], 1, -1, -2)};
    EXPECT_FALSE(firstDistributedPlanarMaterialContact(separate, 0, 0, 1, {}));
    EXPECT_FALSE(firstDistributedPlanarMaterialContact({}, 0, 0, 1, {}));
}

TEST(PlanarMaterialSweep, OnlyExposedEdgesOfAConnectedSubdividedSourceEnterTheSweep)
{
    std::vector<PlanarMaterialTriangle> t;
    constexpr int n = 32;
    for (int j = 0; j<n; ++j) for (int i = 0; i<n; ++i) {
        const Real x = Real(i)/n, y = Real(j)/n, h = 1./n;
        for (int upper = 0; upper<2; ++upper) {
            auto a = branch(true, 0);
            a.source_simplex = static_cast<LocalIndex>(t.size());
            if (upper) {
                a.departure = {{{x+h, y+h, 0}, {x, y+h, 0}, {x+h, y, 0}}};
                a.interface_edges = {j+1 == n ? 3u : 0u, 0u, i+1 == n ? 4u : 0u};
            } else {
                a.departure = {{{x, y, 0}, {x+h, y, 0}, {x, y+h, 0}}};
                a.interface_edges = {j == 0 ? 1u : 0u, 0u, i == 0 ? 2u : 0u};
            }
            a.arrival = a.departure;
            t.push_back(std::move(a));
        }
    }
    EXPECT_FALSE(firstDistributedPlanarMaterialContact(t, 0, 0, 1, {}));
}
using T=interfaces::PlanarMaterialTriangle;
using P=std::array<Real,3>;
using C=interfaces::PlanarTriangleCoordinates;
T reaching(unsigned group, Real x, Real y0, Real y1, P tip, P move, bool left){
    T t;t.source_parent_global_id=0;t.source_region=group;t.source_simplex=0;
    t.arrival=left?C{P{x,y0,0},P{x,y1,0},tip}:C{P{x,y1,0},P{x,y0,0},tip};
    t.departure=t.arrival;
    for(auto& p:t.departure)for(int d=0;d<2;++d)p[d]-=move[d];
    t.source_coordinates=t.departure;
    t.interface_edges={3u*group+1,3u*group+2,3u*group+3};
    C u{};u.fill(move);return t.withLinearVelocityInTime(1,u,u);
}
TEST(PlanarMaterialSweep, SimultaneousAdmissibleAndClipped) {
    forms::test::SingleTriangleMeshAccess mesh;
    const T a=reaching(11,.75,.0625,.09375,{.71875,.078125,0},{.03125,0,0},true);
    const T b=reaching(12,.75,.0625,.09375,{.78125,.078125,0},{-.03125,0,0},false);
    const T c=reaching(13,.375,.6875,.75,{.1875,.5,0},{.0625,.25,0},true);
    const T d=reaching(14,.375,.6875,.75,{.50,.3125,0},{-.0625,.25,0},false);
    const std::array ab{a,b},cd{c,d};const std::array all{a,b,c,d};
    const auto event=[](const auto& paths){return firstDistributedPlanarMaterialContact(paths,0,0,1,{});};
    const auto first=event(ab),second=event(cd),both=event(all);
    ASSERT_TRUE(first);ASSERT_TRUE(second);ASSERT_TRUE(both);
    ASSERT_TRUE(first->positive_span && second->positive_span && both->positive_span);
    EXPECT_EQ(first->time,second->time);EXPECT_EQ(second->time,(std::array<Real,2>{1,1}));

    interfaces::CutInterfaceDomainRequest req;req.generated_domain_id="test";req.interface_marker=1;
    req.source=interfaces::LevelSetInterfaceSource::fromEvaluator("test",1,1); req.quadrature_order=2;
    const auto cut=buildDistributedPlanarMaterialCut(req,mesh,all,{});const auto lay=dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
    const auto verify=[&](const auto& e){return planarMaterialContactSharesSupport(e,cut,lay,mesh,{});};
    bool ok1=verify(*first),ok2=verify(*second),okall=verify(*both);
    std::set<std::uint64_t> nonempty;for(const auto&o:cut.overlaps)nonempty.insert(o.source_region);
    EXPECT_EQ(nonempty.size(),4u);EXPECT_TRUE(ok1);EXPECT_FALSE(ok2);EXPECT_FALSE(okall);
    auto edited=cut;
    for(const auto id:second->sources){
        auto fake=cut.overlaps.front();
        fake.source_parent_global_id=id.parent;fake.source_region=id.region;fake.source_simplex=id.simplex;
        edited.overlaps.push_back(fake);
    }
    EXPECT_THROW(edited.validateRegisteredOverlaps(),std::exception);
    auto forged=planarMaterialContactSharesSupport(*second,edited,lay,mesh,{});
    EXPECT_FALSE(forged);
}

TEST(PlanarMaterialSweep, ReceivingChartWithReusedIdentifiersMustMatchTheIncomingMaterial)
{
    forms::test::SingleTriangleMeshAccess mesh;
    interfaces::CutInterfaceDomainRequest req;
    req.generated_domain_id = "provenance";
    req.interface_marker = 1;
    req.source = interfaces::LevelSetInterfaceSource::fromEvaluator("provenance",1,1);
    req.quadrature_order = 2;
    const auto pair = [](Real speed) {
        return std::array{reaching(11,.75,.0625,.09375,{.71875,.078125,0},{speed,0,0},true),
            reaching(12,.75,.0625,.09375,{.78125,.078125,0},{-speed,0,0},false)};
    };
    const auto a = pair(.03125), b = pair(.015625);
    const auto hit_a = firstDistributedPlanarMaterialContact(a,0,0,1,{});
    const auto hit_b = firstDistributedPlanarMaterialContact(b,0,0,1,{});
    ASSERT_TRUE(hit_a && hit_b);
    EXPECT_FALSE(hit_a->sameMaterialEvent(*hit_b));
    const auto cut = buildDistributedPlanarMaterialCut(req,mesh,b,{});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
    EXPECT_TRUE(planarMaterialContactSharesSupport(*hit_b,cut,layout,mesh,{}));
    EXPECT_FALSE(planarMaterialContactSharesSupport(*hit_a,cut,layout,mesh,{}));
    const std::array swapped{
        reaching(11,.75,.0625,.09375,{.78125,.078125,0},{.03125,0,0},true),
        reaching(12,.75,.0625,.09375,{.71875,.078125,0},{-.03125,0,0},false)};
    const auto reversed=buildDistributedPlanarMaterialCut(req,mesh,swapped,{});
    const auto reversed_layout=dofs::buildPlanarMaterialP1Layout(reversed,mesh,{});
    EXPECT_FALSE(planarMaterialContactSharesSupport(*hit_a,reversed,reversed_layout,mesh,{}));
}

TEST(PlanarMaterialSweep, ACorrectedExtensionMustRetainWetMaterialFromTheRequestedInterval)
{
    forms::test::SingleTriangleMeshAccess mesh;
    interfaces::CutInterfaceDomainRequest req;
    req.generated_domain_id = "extension";
    req.interface_marker = 1;
    req.source = interfaces::LevelSetInterfaceSource::fromEvaluator("extension",1,1);
    req.quadrature_order = 2;
    const auto pair = [](double lo) {
        return std::array{reaching(11,.375,lo,.75,{.1875,.5,0},{.0625,.25,0},true),
            reaching(12,.375,lo,.75,{.5,.3125,0},{-.0625,.25,0},false)};
    };
    const auto corrected = pair(.59375);
    const auto actual = firstDistributedPlanarMaterialContact(corrected,0,0,1,{});
    ASSERT_TRUE(actual && actual->positive_span);
    const auto cut = buildDistributedPlanarMaterialCut(req,mesh,corrected,{});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
    for (double lo : {.609375,.625,.6875}) {
        const auto selected = firstDistributedPlanarMaterialContact(pair(lo),0,0,1,{});
        ASSERT_TRUE(selected && selected->positive_span);
        ASSERT_TRUE(actual->coversMaterialEvent(*selected));
        EXPECT_FALSE(selected->coversMaterialEvent(*actual));
        interfaces::PlanarMaterialContact wet;
        ASSERT_TRUE(planarMaterialContactSharesSupport(*actual,cut,layout,mesh,{},nullptr,&wet));
        EXPECT_EQ(wet.intersectsEachMaterialSpan(*selected),lo<.625);
    }
}

TEST(PlanarMaterialSweep, APositiveWetRemainderSurvivesClippingWhileASingleEndpointDoesNot)
{
    forms::test::SingleTriangleMeshAccess mesh;
    interfaces::CutInterfaceDomainRequest request;
    request.generated_domain_id="clipped";
    request.interface_marker=1;
    request.source=interfaces::LevelSetInterfaceSource::fromEvaluator("clipped",1,1);
    request.quadrature_order=2;
    // The fixed host contains x+y<=1. The vertical contact starts at x=.375.
    for (const double y : {.60,.625}) {
        const std::array paths{
            reaching(11,.375,y,.75,{.2,.5,0},{.0625,.25,0},true),
            reaching(12,.375,y,.75,{.5,.3125,0},{-.0625,.25,0},false)};
        const auto event=firstDistributedPlanarMaterialContact(paths,0,0,1,{});
        ASSERT_TRUE(event && event->positive_span);
        const auto cut=buildDistributedPlanarMaterialCut(request,mesh,paths,{});
        const auto layout=dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
        EXPECT_EQ(planarMaterialContactSharesSupport(*event,cut,layout,mesh,{}), y<.625);
        const auto other=buildDistributedPlanarMaterialCut(request,mesh,paths,{});
        EXPECT_FALSE(planarMaterialContactSharesSupport(*event,other,layout,mesh,{}));
    }
}

TEST(PlanarMaterialSweep, SubdividingAPartlyClippedWetSpanPreservesItsReceivingIncidence)
{
    forms::test::SingleTriangleMeshAccess mesh;
    interfaces::CutInterfaceDomainRequest request;
    request.generated_domain_id = "subdivision";
    request.interface_marker = 1;
    request.source = interfaces::LevelSetInterfaceSource::fromEvaluator("subdivision",1,1);
    request.quadrature_order = 2;
    const P tip{.1875,.5,0}, velocity{.0625,.25,0};
    auto lower = reaching(11,.375,.59375,.6875,tip,velocity,true);
    auto upper = reaching(11,.375,.6875,.75,tip,velocity,true);
    lower.interface_edges[1] = upper.interface_edges[2] = 0;
    upper.source_simplex = 1;
    const auto other = reaching(12,.375,.59375,.75,{.5,.3125,0},{-.0625,.25,0},false);
    const std::array paths{lower,upper,other};
    const auto event = firstDistributedPlanarMaterialContact(paths,0,0,1,{});
    ASSERT_TRUE(event && event->positive_span);
    const auto cut = buildDistributedPlanarMaterialCut(request,mesh,paths,{});
    const auto layout = dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
    EXPECT_TRUE(planarMaterialContactSharesSupport(*event,cut,layout,mesh,{}));
}

TEST(PlanarMaterialSweep, AnExteriorBranchAtTheSubdivisionVertexPreservesTheInteriorWetSector)
{
    forms::test::SingleTriangleMeshAccess mesh;
    interfaces::CutInterfaceDomainRequest request;
    request.generated_domain_id="outer_branch";
    request.interface_marker=1;
    request.source=interfaces::LevelSetInterfaceSource::fromEvaluator("outer_branch",1,1);
    request.quadrature_order=2;
    const P tip{.1875,.5,0}, velocity{.0625,.25,0};
    auto lower=reaching(11,.375,.59375,.6875,tip,velocity,true);
    auto upper=reaching(11,.375,.6875,.75,tip,velocity,true);
    lower.interface_edges[1]=upper.interface_edges[2]=0;
    upper.source_simplex=1;
    const auto other=reaching(12,.375,.59375,.75,{.5,.3125,0},{-.0625,.25,0},false);
    // This additional triangle in the same unlabelled parent region touches
    // the split front at its accepted midpoint. It occupies the opposite
    // sector and advects completely outside the receiving host.
    T lobe;
    lobe.source_parent_global_id=0;
    lobe.source_region=11;
    lobe.source_simplex=2;
    lobe.interface_edges={41,42,43};
    lobe.arrival=lobe.departure=lobe.source_coordinates={{{.3125,.4375,0},{.328125,.4375,0},{.328125,.453125,0}}};
    C upward; upward.fill({.0625,.625,0});
    const std::array paths{lower,upper,other,lobe.withLinearVelocityInTime(1,upward,upward)};
    const auto contact=firstDistributedPlanarMaterialContact(paths,0,0,1,{});
    ASSERT_TRUE(contact && contact->positive_span);
    EXPECT_EQ(contact->time,(std::array<Real,2>{1,1}));
    const auto cut=buildDistributedPlanarMaterialCut(request,mesh,paths,{});
    const auto layout=dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
    EXPECT_TRUE(planarMaterialContactSharesSupport(*contact,cut,layout,mesh,{}));
}

TEST(PlanarMaterialSweep, LocalizationMatchesPhysicalAndMaterialSpanUnionsAcrossChangedSimplexIds)
{
    auto a=branch(true,1), b=move(branch(false,1),1,1,1);
    const auto event=[](const auto& x){return firstDistributedPlanarMaterialContact(x,0,0,1,{});};
    const auto original=event(std::array{a,b});
    auto top=a, bottom=a;
    top.departure[1][1]=.5;
    bottom.departure[0][1]=.5;
    top.arrival=top.departure;
    bottom.arrival=bottom.departure;
    top.source_region=bottom.source_region=77;
    top.source_simplex=82;
    bottom.source_simplex=91;
    auto split=event(std::array{bottom,b,top});
    ASSERT_TRUE(original && split);
    EXPECT_TRUE(original->sameMaterialEvent(*split));
    bottom.interface_edges[0]+=1;
    const auto different_label=event(std::array{bottom,b,top});
    ASSERT_TRUE(different_label);
    EXPECT_FALSE(original->sameMaterialEvent(*different_label));
    auto different_departure=move(branch(false,2),1,2,2);
    const auto different_particles=event(std::array{a,different_departure});
    ASSERT_TRUE(different_particles);
    EXPECT_FALSE(original->sameMaterialEvent(*different_particles));
}

TEST(PlanarMaterialSweep, TwoContactsOfTheSameConnectedDonorsStayIndependentAtAPinchedBoundary)
{
    forms::test::SingleTriangleMeshAccess mesh;
    interfaces::CutInterfaceDomainRequest request;
    request.generated_domain_id="pinched";
    request.interface_marker=1;
    request.source=interfaces::LevelSetInterfaceSource::fromEvaluator("pinched",1,1);
    request.quadrature_order=2;
    for (double gap : {0.,1./64}) {
        std::vector<T> seeds,paths;
        for (bool left : {false,true}) {
            const double sign=left ? 1 : -1;
            const double velocity=sign/16;
            const auto point=[&](double depth,double y) { return P{.375-sign*depth-velocity,y-.25,0}; };
            std::vector<C> triangles;
            const auto quad=[&](P a,P b,P c,P d) {
                if (left) { triangles.push_back({a,b,c}); triangles.push_back({a,c,d}); }
                else { triangles.push_back({c,b,a}); triangles.push_back({d,c,a}); }
            };
            const std::array<double,4> rear_y{.515625,.546875,.6875,.71875};
            for (unsigned i=1; i<rear_y.size(); ++i)
                quad(point(.0625,rear_y[i-1]),point(.03125,rear_y[i-1]),
                     point(.03125,rear_y[i]),point(.0625,rear_y[i]));
            // The rear strip connects each donor's two arms. At zero gap
            // the arms also touch at a single vertex of the front boundary.
            quad(point(.03125,rear_y[0]),point(0,.5),point(0,.625),point(.03125,rear_y[1]));
            quad(point(.03125,rear_y[2]),point(0,.625+gap),point(0,.75),point(.03125,rear_y[3]));
            std::map<std::pair<P,P>,int> count;
            for (const auto& tri : triangles)
                for (unsigned i=0; i<3; ++i) ++count[std::minmax(tri[i],tri[(i+1)%3])];
            for (const auto& tri : triangles) {
                T t;
                t.source_parent_global_id=0;
                t.source_region=left ? 11 : 12;
                t.source_simplex=seeds.size();
                t.arrival=t.departure=t.source_coordinates=tri;
                for (unsigned i=0; i<3; ++i)
                    if (count.at(std::minmax(tri[i],tri[(i+1)%3]))==1) t.interface_edges[i]=t.source_region;
                seeds.push_back(t);
                C u; u.fill({velocity,.25,0});
                paths.push_back(t.withLinearVelocityInTime(1,u,u));
            }
        }
        const auto initial=buildDistributedPlanarMaterialCut(request,mesh,seeds,{});
        const auto before=dofs::buildPlanarMaterialP1Layout(initial,mesh,{}).componentRows();
        ASSERT_EQ(std::set<GlobalIndex>(before.begin(),before.end()).size(),2u);
        const auto event=firstDistributedPlanarMaterialContact(paths,0,0,1,{},
            [](GlobalIndex,std::uint64_t region){return GlobalIndex(region);});
        ASSERT_TRUE(event && event->positive_span);
        EXPECT_EQ(event->time,(std::array<Real,2>{1,1}));
        const auto cut=buildDistributedPlanarMaterialCut(request,mesh,paths,{});
        const auto layout=dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
        EXPECT_FALSE(planarMaterialContactSharesSupport(*event,cut,layout,mesh,{})) << gap;
        // Exposed interface tags select the faces to sweep. Untagged side
        // edges can also bound an actual gap in the incident material fan.
        auto fronts=paths;
        for (auto& t : fronts) for (unsigned j=0; j<3; ++j)
            if (t.arrival[j][0]!=.375 || t.arrival[(j+1)%3][0]!=.375) t.interface_edges[j]=0;
        const auto only_front=firstDistributedPlanarMaterialContact(fronts,0,0,1,{},
            [](GlobalIndex,std::uint64_t region){return GlobalIndex(region);});
        ASSERT_TRUE(only_front && only_front->positive_span);
        EXPECT_FALSE(planarMaterialContactSharesSupport(*only_front,cut,layout,mesh,{})) << gap;
    }
}

TEST(PlanarMaterialSweep, ConnectedSelfContactOutsideTheReceivingMesh){
    forms::test::SingleTriangleMeshAccess mesh;
    const P L{.1875,.5,0},R{.50,.3125,0},B{.375,.6875,0},H{.375,.75,0};
    const P qL{.234375,.546875,0},qR{.46875,.40625,0};
    const P pl{.0625,.25,0},pr{-.0625,.25,0};
    std::vector<T> pieces;
    auto add=[&](C end,C vel,std::array<std::uint64_t,3> edges){
        T t;t.source_parent_global_id=0;t.source_region=71;t.source_simplex=pieces.size();
        t.departure=end;
        for(int i=0;i<3;++i)for(int j=0;j<2;++j)t.departure[i][j]-=vel[i][j];
        t.source_coordinates=t.departure;t.arrival=end;t.interface_edges=edges;
        pieces.push_back(t.withLinearVelocityInTime(1,vel,vel));
    };
    add({B,H,qL},{pl,pl,pl},{1,0,2});add({qL,H,L},{pl,pl,pl},{0,3,0});
    add({H,B,qR},{pr,pr,pr},{4,5,0});add({H,qR,R},{pr,pr,pr},{0,0,6});
    add({L,R,qR},{pl,pr,pr},{7,0,0});add({L,qR,qL},{pl,pr,pl},{0,8,0});
    interfaces::CutInterfaceDomainRequest req;req.generated_domain_id="connected";req.interface_marker=1;
    req.source=interfaces::LevelSetInterfaceSource::fromEvaluator("connected",1,1);req.quadrature_order=2;
    const auto event=firstDistributedPlanarMaterialContact(pieces,0,0,1,{});
    ASSERT_TRUE(event && event->positive_span);EXPECT_EQ(event->time,(std::array<Real,2>{1,1}));
    EXPECT_TRUE(B[0]+B[1]>1 && H[0]+H[1]>1);
    const auto cut=buildDistributedPlanarMaterialCut(req,mesh,pieces,{});const auto lay=dofs::buildPlanarMaterialP1Layout(cut,mesh,{});
    EXPECT_FALSE(planarMaterialContactSharesSupport(*event,cut,lay,mesh,{}));
}
}
}
