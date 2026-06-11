set(TEST_FIXTURES_DIR "${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

# ── helper: create a test executable that links GDAL + OpenMP ───────────────
function(gdal_unet_test name src)
    add_executable(${name} ${src})
    target_include_directories(${name} PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(${name} PRIVATE GDAL::GDAL OpenMP::OpenMP_CXX)
    target_compile_options(${name} PRIVATE -O2 -Wall -Wextra)
    target_compile_definitions(${name} PRIVATE
        FIXTURES_DIR="${TEST_FIXTURES_DIR}"
    )
    add_test(NAME ${name} COMMAND ${name})
endfunction()

# ── CPU op unit tests ────────────────────────────────────────────────────────
gdal_unet_test(test_ops_cpu test_ops_cpu.cpp)

# ── GeoTIFF I/O roundtrip ────────────────────────────────────────────────────
gdal_unet_test(test_geotiff_io test_geotiff_io.cpp)

# ── graph.json parsing ───────────────────────────────────────────────────────
gdal_unet_test(test_graph_load test_graph_load.cpp)

# ── OpenCL vs CPU comparison ─────────────────────────────────────────────────
if(HAVE_OPENCL)
    add_executable(test_ops_ocl test_ops_ocl.cpp
        ${CMAKE_SOURCE_DIR}/src/ops_ocl.cpp)
    target_include_directories(test_ops_ocl PRIVATE
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_compile_definitions(test_ops_ocl PRIVATE
        HAVE_OPENCL=1
        CL_HPP_TARGET_OPENCL_VERSION=200
        CL_HPP_MINIMUM_OPENCL_VERSION=120
        CL_HPP_ENABLE_EXCEPTIONS
        FIXTURES_DIR="${TEST_FIXTURES_DIR}"
    )
    target_compile_options(test_ops_ocl PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(test_ops_ocl PRIVATE
        GDAL::GDAL OpenMP::OpenMP_CXX OpenCL::OpenCL)
    add_test(NAME test_ops_ocl COMMAND test_ops_ocl)
endif()

# ── end-to-end shell test ────────────────────────────────────────────────────
add_test(
    NAME  test_e2e
    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/test_e2e.sh
            $<TARGET_FILE:gdal-unet-infer>
            ${TEST_FIXTURES_DIR}
)
# Ensure the binary is built before the e2e test runs.
set_tests_properties(test_e2e PROPERTIES DEPENDS gdal-unet-infer)
