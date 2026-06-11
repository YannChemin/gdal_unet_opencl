// common_test.hpp — minimal test framework: CHECK macros + summary.
#pragma once
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

static int g_pass = 0;
static int g_fail = 0;
static const char* g_suite = "";

inline void suite(const char* name) {
    g_suite = name;
    std::cerr << "\n=== " << name << " ===\n";
}

#define CHECK(expr) \
    do { \
        if (expr) { \
            ++g_pass; \
        } else { \
            std::cerr << "  FAIL [" << g_suite << "] " #expr \
                      << "  (" __FILE__ ":" << __LINE__ << ")\n"; \
            ++g_fail; \
        } \
    } while(0)

#define CHECK_EQ(a, b) \
    do { \
        auto _a = (a); auto _b = (b); \
        if (_a == _b) { ++g_pass; } else { \
            std::cerr << "  FAIL [" << g_suite << "] " #a " == " #b \
                      << "  got " << _a << " vs " << _b \
                      << "  (" __FILE__ ":" << __LINE__ << ")\n"; \
            ++g_fail; \
        } \
    } while(0)

#define CHECK_NEAR(a, b, tol) \
    do { \
        float _a = static_cast<float>(a); \
        float _b = static_cast<float>(b); \
        float _t = static_cast<float>(tol); \
        if (std::abs(_a - _b) <= _t) { ++g_pass; } else { \
            std::cerr << "  FAIL [" << g_suite << "] |" #a " - " #b "| <= " #tol \
                      << "  got |" << _a << " - " << _b << "| = " << std::abs(_a-_b) \
                      << "  (" __FILE__ ":" << __LINE__ << ")\n"; \
            ++g_fail; \
        } \
    } while(0)

inline int test_summary() {
    std::cerr << "\n" << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail > 0 ? 1 : 0;
}
