// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef UTILS_H 
#define UTILS_H 

#include "Array.h"

#include <optional>
#include <string>

#ifdef _WIN32
// Windows versions of the <dlfcn.h> functions used to load the 0D and 1D interface libraries.
inline constexpr int RTLD_LAZY = 1;
void* dlopen(const char* file, int mode);
void* dlsym(void* handle, const char* name);
int dlclose(void* handle);
char* dlerror();
#else
#include <dlfcn.h>
#endif

namespace utils {

class stackType
{
  public:
    /// Maximum length of the stack
    int maxN = 0;

    /// Current size of stack
    int n = 0;

    /// Values inside stack
    Vector<int> v;
};

class queueType
{
  public:
    int n = 0;
    int maxN = 0;
    Vector<int> v;
};


bool btest(int value, int pos);

int CountBits(int n);

double cput();

/**
 * @brief Return the generalized-alpha force evaluation time.
 *
 * Time-dependent loads contributing to a residual are evaluated at
 * \f$t_{n+\alpha_f}\f$, while \p endpoint_time is \f$t_{n+1}\f$.
 */
double generalized_alpha_time(double endpoint_time, double time_step,
                              double alpha_f);

Vector<double> cross(const Array<double>& V);

bool dequeue(queueType& que, int& iVal);
void enqueue(queueType& que, int iVal);

int ibclr(int value, int pos);
int ibset(int value, int pos);
bool is_zero(double value1, double value2=0.0);

double mem_usage(const bool print_usage=false, const std::string& prefix="");

template <typename Predicate>
std::optional<std::string> find_shared_library(const std::string& base, Predicate accept)
{
  for (const auto* suffix : {".so", ".dylib", ".dll"}) {
    auto path = base + suffix;
    if (accept(path)) return path;
  }
  return std::nullopt;
}

// Run an executable with one filename argument and wait for successful completion.
void run_process(std::string executable, std::string input_file);

/**
 * @brief Compute the square of the Euclidean norm of a vector.
 */
double norm_squared(const Vector<double>& U);

/**
 * @brief Compute the square of the Frobenius norm of an array.
 *
 * The square of the Frobenius norm is the sum of the squares of all elements in
 * the array.
 */
double norm_squared(const Array<double>& U);

/**
 * @brief Compute the Euclidean norm of a vector.
 */
double norm(const Vector<double> &U);

/**
 * @brief Compute the Frobenius norm of an array.
 *
 * The Frobenius norm is the square root of the sum of the squares of all
 * elements in the array.
 */
double norm(const Array<double> &U);

void print_mem(const std::string& type, const std::string& prefix, const double memory_in_use, const double memory_returned);
void print_stats(const std::string& type, const std::string& prefix, const int allocated, const int active);

bool pull_stack(stackType& stk, int& iVal);
void push_stack(stackType& stk, int iVal);
void push_stack(stackType& stk, std::initializer_list<int> values);

int sign(double value);

void swap(int& value1, int& value2);

void find_loc(const Array<int>& array, int value, std::array<int, 2>& ind);

};

#endif

