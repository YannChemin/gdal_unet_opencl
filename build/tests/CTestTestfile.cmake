# CMake generated Testfile for 
# Source directory: /home/yann/dev/gdal_unet/tests
# Build directory: /home/yann/dev/gdal_unet/build/tests
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test_ops_cpu "/home/yann/dev/gdal_unet/build/tests/test_ops_cpu")
set_tests_properties(test_ops_cpu PROPERTIES  _BACKTRACE_TRIPLES "/home/yann/dev/gdal_unet/tests/CMakeLists.txt;15;add_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;19;gdal_unet_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;0;")
add_test(test_geotiff_io "/home/yann/dev/gdal_unet/build/tests/test_geotiff_io")
set_tests_properties(test_geotiff_io PROPERTIES  _BACKTRACE_TRIPLES "/home/yann/dev/gdal_unet/tests/CMakeLists.txt;15;add_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;22;gdal_unet_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;0;")
add_test(test_graph_load "/home/yann/dev/gdal_unet/build/tests/test_graph_load")
set_tests_properties(test_graph_load PROPERTIES  _BACKTRACE_TRIPLES "/home/yann/dev/gdal_unet/tests/CMakeLists.txt;15;add_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;25;gdal_unet_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;0;")
add_test(test_ops_ocl "/home/yann/dev/gdal_unet/build/tests/test_ops_ocl")
set_tests_properties(test_ops_ocl PROPERTIES  _BACKTRACE_TRIPLES "/home/yann/dev/gdal_unet/tests/CMakeLists.txt;45;add_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;0;")
add_test(test_e2e "/home/yann/dev/gdal_unet/tests/test_e2e.sh" "/home/yann/dev/gdal_unet/build/gdal-unet-infer" "/home/yann/dev/gdal_unet/tests/fixtures")
set_tests_properties(test_e2e PROPERTIES  DEPENDS "gdal-unet-infer" _BACKTRACE_TRIPLES "/home/yann/dev/gdal_unet/tests/CMakeLists.txt;49;add_test;/home/yann/dev/gdal_unet/tests/CMakeLists.txt;0;")
