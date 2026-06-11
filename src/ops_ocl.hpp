// ops_ocl.hpp — OpenCL context + op dispatch.
// Compiled only when HAVE_OPENCL is defined.
#pragma once

#ifdef HAVE_OPENCL

#include "common.hpp"
#include "graph.hpp"
#include "tensor.hpp"

#include <CL/opencl.hpp>

#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

// ---- context ---------------------------------------------------------------

struct OCLCtx {
    cl::Platform  platform;
    cl::Device    device;
    cl::Context   ctx;
    cl::CommandQueue queue;
    cl::Program   prog;
    bool ok = false;
    std::string device_name;

    // Try to init OpenCL: GPU first, then CPU (PoCL).
    // Returns false if no OpenCL is available.
    bool init(bool prefer_gpu = true);

    // Upload host data to a device buffer (read-only).
    cl::Buffer upload(const float* data, size_t n) const;

    // Allocate device buffer for output (write-only from host perspective).
    cl::Buffer alloc(size_t n) const;

    // Read device buffer back to host vector.
    void read(const cl::Buffer& buf, float* dst, size_t n) const;
};

// Defined in ops_ocl.cpp.
bool ocl_ctx_init(OCLCtx& c, bool prefer_gpu);
Tensor ocl_execute(OCLCtx& c, const OpNode& op,
                   const std::unordered_map<std::string, Tensor>& store);

#endif  // HAVE_OPENCL
