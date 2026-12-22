/* Copyright (c) Stanford University, The Regents of the University of California, and others.
 *
 * All Rights Reserved.
 *
 * See Copyright-SimVascular.txt for additional details.
 */

#include "Core/NumericValidation.h"
#include "Core/OptionSchema.h"
#include "Core/ParameterValue.h"

#include <gtest/gtest.h>

#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace svmp::FE;

constexpr Real kNaN = std::numeric_limits<Real>::quiet_NaN();
constexpr Real kInf = std::numeric_limits<Real>::infinity();

TEST(NumericBounds, AClosedLowerBoundAdmitsItsValue)
{
    EXPECT_TRUE(numeric::withinBounds(0.0, 0.0, false, std::nullopt, false));
    EXPECT_TRUE(numeric::withinBounds(1.0, 0.0, false, std::nullopt, false));
    EXPECT_FALSE(numeric::withinBounds(-1e-300, 0.0, false, std::nullopt, false));
    EXPECT_TRUE(numeric::withinBounds(-0.0, 0.0, false, std::nullopt, false));
}

TEST(NumericBounds, AnOpenLowerBoundRefusesItsValueAndNaN)
{
    EXPECT_FALSE(numeric::withinBounds(0.0, 0.0, true, std::nullopt, false));
    EXPECT_TRUE(numeric::withinBounds(1e-300, 0.0, true, std::nullopt, false));
    EXPECT_FALSE(numeric::withinBounds(kNaN, 0.0, true, std::nullopt, false));
    EXPECT_TRUE(numeric::withinBounds(kNaN, 0.0, false, std::nullopt, false));
}

TEST(NumericBounds, AClosedUpperBoundAdmitsItsValue)
{
    EXPECT_TRUE(numeric::withinBounds(2.0, std::nullopt, false, 2.0, false));
    EXPECT_FALSE(numeric::withinBounds(2.0000000000000004, std::nullopt, false, 2.0, false));
    EXPECT_FALSE(numeric::withinBounds(kInf, std::nullopt, false, 2.0, false));
}

TEST(NumericBounds, AnOpenUpperBoundRefusesItsValueAndNaN)
{
    EXPECT_FALSE(numeric::withinBounds(2.0, std::nullopt, false, 2.0, true));
    EXPECT_TRUE(numeric::withinBounds(1.9999999999999998, std::nullopt, false, 2.0, true));
    EXPECT_FALSE(numeric::withinBounds(kNaN, std::nullopt, false, 2.0, true));
    EXPECT_TRUE(numeric::withinBounds(kNaN, std::nullopt, false, 2.0, false));
}

TEST(NumericBounds, NoBoundAdmitsEveryValue)
{
    for (const Real value : {-kInf, -1.0, 0.0, 1.0, kInf, kNaN}) {
        EXPECT_TRUE(numeric::withinBounds(value, std::nullopt, true, std::nullopt, true)) << value;
    }
}

TEST(NumericBounds, TheRealCodecDecidesAsTheBoundsDo)
{
    // RealCodec::parse reads its bounds through withinBounds: the decision of every bound kind is the function's.
    const options::RealCodec positive{.minimum = 0.0, .open_minimum = true};
    const options::RealCodec fraction{.minimum = 0.0, .maximum = 1.0, .open_maximum = true};
    for (const Real value : {-1.0, -0.0, 0.0, 0.5, 1.0, 2.0}) {
        std::string error;
        (void)positive.parse(std::to_string(value), error);
        EXPECT_EQ(error.empty(), numeric::withinBounds(value, 0.0, true, std::nullopt, false)) << value;
        error.clear();
        (void)fraction.parse(std::to_string(value), error);
        EXPECT_EQ(error.empty(), numeric::withinBounds(value, 0.0, false, 1.0, true)) << value;
    }
}

// A spec and a codec with the same bounds, open flags and finiteness admit the
// same reals: params::admits decides as options::RealCodec::parse.
TEST(ParameterAdmission, AdmitsAsTheRealCodecParsesOnTheSameInputs)
{
    struct Pair {
        params::Spec spec;
        options::RealCodec codec;
    };
    const std::vector<Pair> pairs{
        {params::Spec{.key = "p", .type = params::ValueType::Real, .lower_bound = 0.0, .lower_bound_open = true,
                      .require_finite = true},
         options::RealCodec{.minimum = 0.0, .open_minimum = true}},
        {params::Spec{.key = "n", .type = params::ValueType::Real, .lower_bound = 0.0, .require_finite = true},
         options::RealCodec{.minimum = 0.0}},
        {params::Spec{.key = "a", .type = params::ValueType::Real, .lower_bound = 0.0, .upper_bound = 3.0,
                      .lower_bound_open = true, .upper_bound_open = true, .require_finite = true},
         options::RealCodec{.minimum = 0.0, .maximum = 3.0, .open_minimum = true, .open_maximum = true}},
        {params::Spec{.key = "u", .type = params::ValueType::Real, .upper_bound = 1.0},
         options::RealCodec{.maximum = 1.0, .require_finite = false}},
    };
    for (const auto& [spec, codec] : pairs) {
        for (const std::string text : {"-1", "-0", "0", "1e-300", "0.5", "1", "3", "4", "inf", "-inf", "nan"}) {
            std::string codec_error;
            const Real value = codec.parse(text, codec_error);
            if (!codec_error.empty() && codec_error.rfind("expected a finite number", 0) != 0 &&
                codec_error.rfind("number ", 0) != 0) {
                continue;  // not a number at all: no value to admit
            }
            const Real parsed = std::stod(text);
            std::string spec_error;
            EXPECT_EQ(params::admits(spec, params::Value{parsed}, 2, spec_error), codec_error.empty())
                << spec.key << " " << text << " (" << value << ")";
        }
    }
}

TEST(ParameterAdmission, ATypeOtherThanTheSpecsIsRefusedFirst)
{
    const params::Spec spec{.key = "k", .type = params::ValueType::Real, .lower_bound = 0.0,
                            .require_finite = true};
    std::string error;
    EXPECT_FALSE(params::admits(spec, params::Value{1}, 2, error));
    EXPECT_NE(error.find("'k'"), std::string::npos);
    EXPECT_NE(error.find("Int"), std::string::npos);
    error.clear();
    EXPECT_TRUE(params::admits(params::Spec{.key = "any"}, params::Value{std::string("x")}, 2, error));
    EXPECT_TRUE(error.empty());
}

// The type rule is the registry's (params::valueTypesCompatible): for a value
// of every kind and a spec of every type.
TEST(ParameterAdmission, TheTypeRuleIsTheRegistrysCompatibility)
{
    using params::ValueType;
    const std::vector<ValueType> types{ValueType::Any,         ValueType::Real,       ValueType::Int,
                                       ValueType::Bool,        ValueType::Vec3,       ValueType::Mat3x3,
                                       ValueType::String,      ValueType::RealVector, ValueType::DenseMatrix,
                                       ValueType::Object};
    for (const auto expected : types) {
        for (const auto actual : types) {
            EXPECT_EQ(params::valueTypesCompatible(expected, actual),
                      expected == ValueType::Any || actual == ValueType::Any || expected == actual);
        }
    }
    const std::vector<params::Value> values{Real{1.0},
                                            1,
                                            true,
                                            params::Vector3{1.0, 2.0, 3.0},
                                            params::Matrix3x3{},
                                            std::string("x"),
                                            std::vector<Real>{1.0},
                                            params::DenseMatrix{.rows = 1, .cols = 1, .data = {1.0}},
                                            params::ObjectPtr{}};
    for (const auto expected : types) {
        for (const auto& value : values) {
            std::string error;
            EXPECT_EQ(params::admits(params::Spec{.key = "k", .type = expected}, value, 2, error),
                      params::valueTypesCompatible(expected, params::typeOf(value)));
        }
    }
}

TEST(ParameterAdmission, RequireFiniteReadsEveryRealOfTheValue)
{
    const params::Spec scalar{.key = "s", .type = params::ValueType::Real, .require_finite = true};
    const params::Spec vector{.key = "v", .type = params::ValueType::Vec3, .require_finite = true};
    std::string error;
    EXPECT_TRUE(params::admits(scalar, params::Value{1.0}, 2, error));
    EXPECT_FALSE(params::admits(scalar, params::Value{kInf}, 2, error));
    EXPECT_NE(error.find("not finite"), std::string::npos);
    EXPECT_FALSE(params::admits(scalar, params::Value{kNaN}, 2, error));
    EXPECT_TRUE(params::admits(vector, params::Value{params::Vector3{0.0, -9.81, 0.0}}, 2, error));
    EXPECT_FALSE(params::admits(vector, params::Value{params::Vector3{0.0, kNaN, 0.0}}, 2, error));
    // Without the flag a non-finite value is a bound question only.
    const params::Spec unchecked{.key = "u", .type = params::ValueType::Real};
    EXPECT_TRUE(params::admits(unchecked, params::Value{kInf}, 2, error));
}

TEST(ParameterAdmission, BoundsReadTheirOpenFlags)
{
    const params::Spec positive{.key = "p", .type = params::ValueType::Real, .lower_bound = 0.0,
                                .lower_bound_open = true, .require_finite = true};
    const params::Spec nonnegative{.key = "n", .type = params::ValueType::Real, .lower_bound = 0.0,
                                   .require_finite = true};
    const params::Spec angle{.key = "a", .type = params::ValueType::Real, .lower_bound = 0.0,
                             .upper_bound = 3.0, .lower_bound_open = true, .upper_bound_open = true};
    std::string error;
    EXPECT_FALSE(params::admits(positive, params::Value{0.0}, 2, error));
    EXPECT_NE(error.find("bounds"), std::string::npos);
    EXPECT_TRUE(params::admits(positive, params::Value{1e-300}, 2, error));
    EXPECT_TRUE(params::admits(nonnegative, params::Value{0.0}, 2, error));
    EXPECT_FALSE(params::admits(nonnegative, params::Value{-1e-300}, 2, error));
    EXPECT_FALSE(params::admits(angle, params::Value{3.0}, 2, error));
    EXPECT_TRUE(params::admits(angle, params::Value{2.5}, 2, error));
    // An integer value is held to the same bounds.
    const params::Spec count{.key = "c", .type = params::ValueType::Int, .lower_bound = 1.0};
    EXPECT_FALSE(params::admits(count, params::Value{0}, 2, error));
    EXPECT_TRUE(params::admits(count, params::Value{1}, 2, error));
}

// Components at an index at or beyond the spatial dimension must be exactly
// zero (either sign); a dimension of zero leaves no free component and a
// dimension of three none to check; values without components are not read.
TEST(ParameterAdmission, ComponentsBeyondTheDimensionMustBeZero)
{
    const params::Spec vector{.key = "g", .type = params::ValueType::Vec3, .require_finite = true,
                              .zero_beyond_dimension = true};
    const params::Spec list{.key = "l", .type = params::ValueType::RealVector, .zero_beyond_dimension = true};
    std::string error;
    EXPECT_TRUE(params::admits(vector, params::Value{params::Vector3{1.0, -9.81, 0.0}}, 2, error));
    EXPECT_TRUE(params::admits(vector, params::Value{params::Vector3{1.0, -9.81, -0.0}}, 2, error));
    EXPECT_FALSE(params::admits(vector, params::Value{params::Vector3{1.0, -9.81, 1e-300}}, 2, error));
    EXPECT_NE(error.find("beyond the spatial dimension"), std::string::npos) << error;
    EXPECT_TRUE(params::admits(vector, params::Value{params::Vector3{1.0, 2.0, 3.0}}, 3, error));
    EXPECT_FALSE(params::admits(vector, params::Value{params::Vector3{0.0, 2.0, 0.0}}, 1, error));
    EXPECT_FALSE(params::admits(vector, params::Value{params::Vector3{1.0, 0.0, 0.0}}, 0, error));
    EXPECT_TRUE(params::admits(vector, params::Value{params::Vector3{0.0, -0.0, 0.0}}, 0, error));
    EXPECT_FALSE(params::admits(vector, params::Value{params::Vector3{1.0, 0.0, 0.0}}, -1, error));
    EXPECT_TRUE(params::admits(list, params::Value{std::vector<Real>{4.0, 5.0, 0.0, 0.0}}, 2, error));
    EXPECT_FALSE(params::admits(list, params::Value{std::vector<Real>{4.0, 5.0, 0.0, 6.0}}, 2, error));
    // The finite rule comes first.
    EXPECT_FALSE(params::admits(vector, params::Value{params::Vector3{kNaN, 0.0, 1.0}}, 2, error));
    EXPECT_NE(error.find("not finite"), std::string::npos) << error;
    // Without the flag a third component is admitted in two dimensions.
    const params::Spec unchecked{.key = "u", .type = params::ValueType::Vec3};
    EXPECT_TRUE(params::admits(unchecked, params::Value{params::Vector3{1.0, 2.0, 3.0}}, 2, error));
    // A scalar has no component to read.
    const params::Spec scalar{.key = "s", .type = params::ValueType::Real, .zero_beyond_dimension = true};
    EXPECT_TRUE(params::admits(scalar, params::Value{7.0}, 0, error));
}

TEST(ParameterAdmission, TheEffectiveValueIsTheValueElseTheDefault)
{
    const params::Spec with_default{.key = "m", .type = params::ValueType::Real, .required = false,
                                    .default_value = params::Value{0.0}};
    const params::Spec without_default{.key = "x", .type = params::ValueType::Real};
    EXPECT_EQ(params::valueOrDefault(with_default, params::Value{2.0}), std::optional<params::Value>(2.0));
    EXPECT_EQ(params::valueOrDefault(with_default, std::nullopt), std::optional<params::Value>(0.0));
    EXPECT_FALSE(params::valueOrDefault(without_default, std::nullopt).has_value());
}

} // namespace
