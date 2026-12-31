# TensorRT inference needs the CUDA runtime headers and library, but not nvcc.
find_package(Threads REQUIRED)
find_path(NVINFER_INCLUDE_DIR NvInfer.h HINTS ENV TENSORRT_ROOT /usr/local/TensorRT
          PATH_SUFFIXES include include/${CMAKE_LIBRARY_ARCHITECTURE})
find_library(NVINFER_LIB nvinfer HINTS ENV TENSORRT_ROOT /usr/local/TensorRT
             PATH_SUFFIXES lib lib64 lib/${CMAKE_LIBRARY_ARCHITECTURE})
find_path(CUDART_INCLUDE_DIR cuda_runtime_api.h
          HINTS ENV CUDA_HOME ENV CUDA_PATH /usr/local/cuda
          PATH_SUFFIXES include targets/${CMAKE_SYSTEM_PROCESSOR}-linux/include)
find_library(CUDART_LIB cudart
             HINTS ENV CUDA_HOME ENV CUDA_PATH /usr/local/cuda
             PATH_SUFFIXES lib64 lib targets/${CMAKE_SYSTEM_PROCESSOR}-linux/lib)
if(NOT NVINFER_INCLUDE_DIR OR NOT NVINFER_LIB OR NOT CUDART_INCLUDE_DIR OR NOT CUDART_LIB)
  message(FATAL_ERROR
    "SP_TENSORRT_ONLY requires TensorRT 10 and CUDA runtime development files. "
    "Check TENSORRT_ROOT and CUDA_HOME or set NVINFER_INCLUDE_DIR, NVINFER_LIB, "
    "CUDART_INCLUDE_DIR and CUDART_LIB explicitly.")
endif()

add_library(rm2027_deps INTERFACE)
target_include_directories(rm2027_deps INTERFACE ${PROJECT_SOURCE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(rm2027_deps INTERFACE
  ${OpenCV_LIBS} Eigen3::Eigen fmt::fmt spdlog::spdlog yaml-cpp
  nlohmann_json::nlohmann_json Threads::Threads)

add_subdirectory(tools)
target_link_libraries(tools PUBLIC rm2027_deps)

add_library(rm2027_trt STATIC
  tasks/auto_aim/armor.cpp
  tasks/auto_aim/solver.cpp
  tasks/auto_aim/target.cpp
  tasks/auto_aim/tracker.cpp
  tasks/auto_aim/aimer.cpp
  tasks/auto_aim/yolo.cpp
  tasks/auto_aim/yolos/yolo11_rm2027_trt.cpp)
target_compile_definitions(rm2027_trt PRIVATE SP_TENSORRT_ONLY SP_ENABLE_TENSORRT)
target_include_directories(rm2027_trt SYSTEM PRIVATE ${NVINFER_INCLUDE_DIR} ${CUDART_INCLUDE_DIR})
target_link_libraries(rm2027_trt PUBLIC rm2027_deps PRIVATE ${NVINFER_LIB} ${CUDART_LIB})

# Offline verification does not link camera SDKs, CAN, ROS, the planner or OpenVINO.
foreach(program rm2027_verify_test rm2027_ekf_video_test)
  add_executable(${program} tests/${program}.cpp)
  target_link_libraries(${program} PRIVATE rm2027_trt tools)
endforeach()

option(SP_TRT_BUILD_STANDARD "Build the TensorRT camera application as well" ON)
if(SP_TRT_BUILD_STANDARD)
  add_subdirectory(io EXCLUDE_FROM_ALL)
  target_link_libraries(io rm2027_deps)
  add_executable(standard src/standard.cpp tasks/auto_aim/shooter.cpp)
  target_link_libraries(standard PRIVATE rm2027_trt tools io)
endif()
