cmake_minimum_required(VERSION 3.15)
project(gdal_unet_infer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- Required dependencies ------------------------------------------------
find_package(GDAL REQUIRED)    # provides GDAL::GDAL
find_package(OpenMP REQUIRED)  # provides OpenMP::OpenMP_CXX

# ---- Optional OpenCL -------------------------------------------------------
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
  message(STATUS "OpenCL found: ${OpenCL_VERSION_STRING}")
  set(HAVE_OPENCL TRUE)
else()
  message(STATUS "OpenCL not found — building with OpenMP only")
  set(HAVE_OPENCL FALSE)
endif()

# ---- Binary ----------------------------------------------------------------
add_executable(gdal-unet-infer
  src/gdal_unet_infer.cpp
  src/ops_ocl.cpp
)

target_include_directories(gdal-unet-infer PRIVATE src)
target_link_libraries(gdal-unet-infer PRIVATE
  GDAL::GDAL
  OpenMP::OpenMP_CXX
)
target_compile_options(gdal-unet-infer PRIVATE -O3 -Wall -Wextra)

if(HAVE_OPENCL)
  target_compile_definitions(gdal-unet-infer PRIVATE
    HAVE_OPENCL=1
    CL_HPP_TARGET_OPENCL_VERSION=200
    CL_HPP_MINIMUM_OPENCL_VERSION=120
    CL_HPP_ENABLE_EXCEPTIONS
  )
  target_link_libraries(gdal-unet-infer PRIVATE OpenCL::OpenCL)
endif()

# Portable RPATH so the binary finds libgdal after install.
if(APPLE)
  set_target_properties(gdal-unet-infer PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "@loader_path/../lib")
else()
  set_target_properties(gdal-unet-infer PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN/../lib"
    INSTALL_RPATH_USE_LINK_PATH TRUE)
endif()

install(TARGETS gdal-unet-infer RUNTIME DESTINATION bin)

enable_testing()
add_subdirectory(tests)
