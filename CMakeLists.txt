# ----------------------------------------------------------------------------
# CMake版本和项目定义
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.12)
project(OpenMMMLP LANGUAGES CXX)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE)
    set (CMAKE_INSTALL_NAME_DIR "@rpath")
    set (EXTRA_COMPILE_FLAGS "-msse2 -stdlib=libc++")
endif(APPLE)

# ----------------------------------------------------------------------------
# 找库
# ----------------------------------------------------------------------------
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(OpenMM REQUIRED)

# main-nucleic 通过内嵌 CPython 调用 openmm.app 生成 XML, 需要 Python 开发库
set(Python3_FIND_STRATEGY LOCATION)
if(NOT Python3_ROOT_DIR AND DEFINED ENV{CONDA_PREFIX})
    set(Python3_ROOT_DIR "$ENV{CONDA_PREFIX}" CACHE PATH
        "Hint for finding the conda env Python")
endif()
find_package(Python3 COMPONENTS Development QUIET)
find_package(Threads REQUIRED)

# ----------------------------------------------------------------------------
# MLP 插件: 共享内存通道 Force (静态库, 直连进可执行文件)
# ----------------------------------------------------------------------------
file(GLOB mlpforce_source_files
    ${CMAKE_CURRENT_SOURCE_DIR}/src/openmmapi/*.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/platforms/reference/*.cpp)
add_library(mlpforce STATIC ${mlpforce_source_files})
target_include_directories(mlpforce
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src/openmmapi
        ${CMAKE_CURRENT_SOURCE_DIR}/src/openmmapi/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mlpforce PUBLIC
    OpenMM::OpenMM Threads::Threads rt)

# ----------------------------------------------------------------------------
# 入口程序（src 下的每个 .cpp 构建一个可执行文件）
# ----------------------------------------------------------------------------
set(entrance_dir ${CMAKE_CURRENT_SOURCE_DIR}/src)
file(GLOB entrance_source_files ${entrance_dir}/*.cpp)

foreach(main_src ${entrance_source_files})
    get_filename_component(main_target ${main_src} NAME_WE)
    add_executable(${main_target} ${main_src})
    target_include_directories(${main_target} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(${main_target} PRIVATE
        OpenMM::OpenMM mlpforce)
    if(main_target STREQUAL "main-nucleic")
        if(NOT Python3_Development_FOUND)
            message(FATAL_ERROR
                "main-nucleic requires Python3 development files, "
                "please activate the conda env before running cmake")
        endif()
        target_link_libraries(${main_target} PRIVATE
            Python3::Python Threads::Threads ${CMAKE_DL_LIBS})
    endif()
    set_target_properties(${main_target} PROPERTIES
        INSTALL_RPATH "$ORIGIN"
        DISABLE_PRECOMPILE_HEADERS ON)
    target_compile_options(${main_target} PRIVATE ${EXTRA_COMPILE_FLAGS})
    target_link_options(${main_target} PRIVATE ${EXTRA_COMPILE_FLAGS})
endforeach(main_src)
