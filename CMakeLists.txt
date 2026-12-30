cmake_minimum_required(VERSION 3.18)

project(CudaBundleAdjustment)

option(ENABLE_SAMPLES   "Build samples" ON)
option(WITH_G2O         "Build sample with g2o (g2o needs to be installed)" OFF)
option(USE_FLOAT32      "Use 32bit float in internal floating-point operations (default is 64bit float)" OFF)
option(BUILD_SHARED_LIB "Build shared library" OFF)
set(CUDA_ARCHS "61;72;75;86" CACHE STRING "List of architectures to generate device code for")

add_subdirectory(src)

if(ENABLE_SAMPLES)
	add_subdirectory(samples)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
	include(CTest)
	if(BUILD_TESTING)
		find_package(Eigen3 REQUIRED)
		add_executable(test_pose_dof_mask tests/test_pose_dof_mask.cpp)
		target_compile_features(test_pose_dof_mask PRIVATE cxx_std_17)
		target_link_libraries(test_pose_dof_mask PRIVATE cuda_bundle_adjustment Eigen3::Eigen)
		add_test(NAME pose_dof_mask COMMAND test_pose_dof_mask)

		add_executable(test_relative_pose_priors tests/test_relative_pose_priors.cpp)
		target_compile_features(test_relative_pose_priors PRIVATE cxx_std_17)
		target_include_directories(test_relative_pose_priors PRIVATE src)
		target_compile_definitions(test_relative_pose_priors PRIVATE $<$<BOOL:${USE_FLOAT32}>:USE_FLOAT32>)
		target_link_libraries(test_relative_pose_priors PRIVATE cuda_bundle_adjustment Eigen3::Eigen)
		add_test(NAME relative_pose_priors COMMAND test_relative_pose_priors)

		add_executable(test_monocular_depth tests/test_monocular_depth.cpp)
		target_compile_features(test_monocular_depth PRIVATE cxx_std_17)
		target_link_libraries(test_monocular_depth PRIVATE cuda_bundle_adjustment Eigen3::Eigen)
		add_test(NAME monocular_depth COMMAND test_monocular_depth)

		add_executable(test_pose_displacement tests/test_pose_displacement.cpp)
		target_compile_features(test_pose_displacement PRIVATE cxx_std_17)
		target_link_libraries(test_pose_displacement PRIVATE cuda_bundle_adjustment Eigen3::Eigen)
		add_test(NAME pose_displacement COMMAND test_pose_displacement)

		add_executable(test_shared_intrinsics tests/test_shared_intrinsics.cpp)
		target_compile_features(test_shared_intrinsics PRIVATE cxx_std_17)
		target_link_libraries(test_shared_intrinsics PRIVATE cuda_bundle_adjustment Eigen3::Eigen)
		add_test(NAME shared_intrinsics COMMAND test_shared_intrinsics)
	endif()
endif()
