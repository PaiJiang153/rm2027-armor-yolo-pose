cmake_minimum_required(VERSION 3.16)
if(NOT DEFINED OpenVINO_DIR)
  if(EXISTS "/opt/intel/openvino_2024.6.0/runtime/cmake")
    set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake")
  elseif(EXISTS "$ENV{HOME}/opt/openvino_2024.6.0/runtime/cmake")
    set(OpenVINO_DIR "$ENV{HOME}/opt/openvino_2024.6.0/runtime/cmake")
  endif()
endif()

find_package(OpenVINO REQUIRED)
# 本仓库 auto_buff 代码实际未使用 Ceres，缺失时不阻断编译
find_package(Ceres QUIET)
if(NOT Ceres_FOUND)
  message(STATUS "Ceres not found -> auto_buff links without Ceres (no ceres includes in source).")
endif()

add_library(auto_buff OBJECT 
    buff_type.cpp
    buff_detector.cpp
    buff_solver.cpp
    buff_aimer.cpp
    buff_target.cpp
    yolo11_buff.cpp
)

target_link_libraries(auto_buff auto_aim openvino::runtime ${CERES_LIBRARIES})