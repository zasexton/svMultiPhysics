// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "Array3.h"

#include <gtest/gtest.h>

TEST(ArrayViews, ColumnWritesUpdateParent)
{
    Array<double> matrix(2, 3);
    matrix(1, 2) = 0.0;
    auto column = matrix.rcol(2);
    column(1) = 5.0;
    EXPECT_EQ(matrix(1, 2), 5.0);
}

TEST(ArrayViews, SliceWritesUpdateParent)
{
    Array3<double> tensor(2, 3, 4);
    tensor(1, 2, 3) = 0.0;
    auto slice = tensor.rslice(3);
    slice(1, 2) = 7.0;
    EXPECT_EQ(tensor(1, 2, 3), 7.0);
}
