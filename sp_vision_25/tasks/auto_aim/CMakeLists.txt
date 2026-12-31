cmake_minimum_required(VERSION 3.16)

if(NOT DEFINED OpenVINO_DIR)
  if(EXISTS "/opt/intel/openvino_2024.6.0/runtime/cmake")
    set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake")
  elseif(EXISTS "$ENV{HOME}/opt/openvino_2024.6.0/runtime/cmake")
    set(OpenVINO_DIR "$ENV{HOME}/opt/openvino_2024.6.0/runtime/cmake")
  endif()
endif()

find_package(OpenVINO REQUIRED COMPONENTS Runtime)

add_subdirectory(planner/tinympc)

find_package(CUDAToolkit QUIET)
find_library(NVINFER_LIB nvinfer HINTS /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu /usr/local/TensorRT/lib)
find_path(NVINFER_INCLUDE_DIR NvInfer.h HINTS /usr/include/aarch64-linux-gnu /usr/include/x86_64-linux-gnu /usr/local/TensorRT/include)

set(AUTO_AIM_SRCS
    armor.cpp
    classifier.cpp
    detector.cpp
    solver.cpp
    aimer.cpp
    target.cpp
    tracker.cpp
    voter.cpp
    shooter.cpp
    yolo.cpp
    yolos/yolov5.cpp
    yolos/yolov8.cpp
    yolos/yolo11.cpp
    yolos/yolo11_rm2027.cpp
    multithread/commandgener.cpp
    multithread/mt_detector.cpp
    planner/planner.cpp
)

if(CUDAToolkit_FOUND AND NVINFER_LIB AND NVINFER_INCLUDE_DIR)
    message(STATUS "[auto_aim] TensorRT found (${NVINFER_LIB}) -> enabling yolo11_rm2027_trt backend")
    list(APPEND AUTO_AIM_SRCS yolos/yolo11_rm2027_trt.cpp)
else()
    message(STATUS "[auto_aim] TensorRT not found -> building OpenVINO-only backends")
endif()

add_library(auto_aim OBJECT ${AUTO_AIM_SRCS})
target_link_libraries(auto_aim io openvino::runtime tinympcstatic)

if(CUDAToolkit_FOUND AND NVINFER_LIB AND NVINFER_INCLUDE_DIR)
    target_compile_definitions(auto_aim PUBLIC SP_ENABLE_TENSORRT)
    target_include_directories(auto_aim PUBLIC ${NVINFER_INCLUDE_DIR})
    target_link_libraries(auto_aim ${NVINFER_LIB} CUDA::cudart)
endif()