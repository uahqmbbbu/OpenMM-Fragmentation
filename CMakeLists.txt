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

# libtorch 只给 client-nucleic 用 (client 不链 OpenMM, 规避 C++ ABI 冲突)。
# 定位优先级: -DLIBTORCH_ROOT=... > 环境变量 LIBTORCH_ROOT / TORCH_HOME
# (沿用旧项目 compile.sh 的约定) > conda 环境里 pip 安装的 torch
# (与 FindOpenMM 的 CONDA_PREFIX 约定一致, 激活环境即可构建)。
# 找不到则跳过 client, 不影响 main 的构建。
# 不用 find_package(Torch): libtorch 2.4 的 Caffe2Config 会
# enable_language(CUDA), 在 cmake >= 3.27 + 新版 gcc 下无法通过;
# client 只链接库、不编译任何 CUDA 代码, 手动定位头文件与库即可。
set(LIBTORCH_ROOT "" CACHE PATH "Path to a libtorch distribution")
if(NOT LIBTORCH_ROOT AND DEFINED ENV{LIBTORCH_ROOT})
    set(LIBTORCH_ROOT "$ENV{LIBTORCH_ROOT}")
endif()
if(NOT LIBTORCH_ROOT AND DEFINED ENV{TORCH_HOME})
    set(LIBTORCH_ROOT "$ENV{TORCH_HOME}")
endif()
if(NOT LIBTORCH_ROOT AND DEFINED ENV{CONDA_PREFIX})
    file(GLOB _conda_torch_dirs
        "$ENV{CONDA_PREFIX}/lib/python3*/site-packages/torch")
    foreach(_dir ${_conda_torch_dirs})
        if(EXISTS "${_dir}/include/torch/script.h")
            set(LIBTORCH_ROOT "${_dir}")
            break()
        endif()
    endforeach()
endif()
find_path(LIBTORCH_INCLUDE_DIR torch/script.h
    HINTS "${LIBTORCH_ROOT}" PATH_SUFFIXES include)
find_library(LIBTORCH_LIBRARY torch
    HINTS "${LIBTORCH_ROOT}" PATH_SUFFIXES lib)
find_library(LIBTORCH_CPU_LIBRARY torch_cpu
    HINTS "${LIBTORCH_ROOT}" PATH_SUFFIXES lib)
find_library(LIBC10_LIBRARY c10
    HINTS "${LIBTORCH_ROOT}" PATH_SUFFIXES lib)
# CUDA 版 libtorch 的可选组件; CPU-only 发行包没有这两个库, 不影响使用
find_library(LIBTORCH_CUDA_LIBRARY torch_cuda
    HINTS "${LIBTORCH_ROOT}" PATH_SUFFIXES lib)
find_library(LIBC10_CUDA_LIBRARY c10_cuda
    HINTS "${LIBTORCH_ROOT}" PATH_SUFFIXES lib)
if(LIBTORCH_INCLUDE_DIR AND LIBTORCH_LIBRARY AND LIBTORCH_CPU_LIBRARY AND
   LIBC10_LIBRARY)
    set(LIBTORCH_FOUND TRUE)
    get_filename_component(LIBTORCH_LIB_DIR "${LIBTORCH_LIBRARY}" DIRECTORY)
endif()

# 探测该 libtorch 的 _GLIBCXX_USE_CXX11_ABI 构建取值: 官方压缩包有
# cxx11 (=1) / pre-cxx11 (=0) 两种, pip/conda 的 torch 常为 0; client 与
# 之不一致会出现 std::string 符号冲突。判据: cxx11 ABI 下导出符号的
# 修饰名含 __cxx11。自动探测, 可 -DLIBTORCH_CXX11_ABI=0/1 手动覆盖。
set(LIBTORCH_CXX11_ABI "" CACHE STRING
    "_GLIBCXX_USE_CXX11_ABI of libtorch (auto-detected if empty)")
if(LIBTORCH_FOUND AND NOT LIBTORCH_CXX11_ABI)
    find_program(NM_EXECUTABLE nm)
    if(NM_EXECUTABLE)
        execute_process(
            COMMAND ${NM_EXECUTABLE} -D --defined-only
                    "${LIBTORCH_CPU_LIBRARY}"
            COMMAND grep -qm1 __cxx11
            RESULT_VARIABLE _cxx11_grep_result)
        if(_cxx11_grep_result EQUAL 0)
            set(LIBTORCH_CXX11_ABI 1)
        else()
            set(LIBTORCH_CXX11_ABI 0)
        endif()
    else()
        set(LIBTORCH_CXX11_ABI 1)
        message(STATUS "nm not found: assuming _GLIBCXX_USE_CXX11_ABI=1 "
            "(override with -DLIBTORCH_CXX11_ABI=0)")
    endif()
    set(LIBTORCH_CXX11_ABI "${LIBTORCH_CXX11_ABI}" CACHE STRING "" FORCE)
    message(STATUS "libtorch: ${LIBTORCH_ROOT} "
        "(_GLIBCXX_USE_CXX11_ABI=${LIBTORCH_CXX11_ABI})")
endif()

# ----------------------------------------------------------------------------
# MLP 插件: 共享内存通道 Force (静态库, 直连进可执行文件)
# ----------------------------------------------------------------------------
find_package(OpenMP)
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
if(OpenMP_CXX_FOUND)
    target_link_libraries(mlpforce PUBLIC OpenMP::OpenMP_CXX)
endif()

# ----------------------------------------------------------------------------
# 入口程序（src 下的每个 .cpp 构建一个可执行文件; client-nucleic 除外,
# 它只链 libtorch, 在文件末尾单独处理）
# ----------------------------------------------------------------------------
set(entrance_dir ${CMAKE_CURRENT_SOURCE_DIR}/src)
file(GLOB entrance_source_files ${entrance_dir}/*.cpp)
list(REMOVE_ITEM entrance_source_files
    ${CMAKE_CURRENT_SOURCE_DIR}/src/client-nucleic.cpp)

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
    install(TARGETS ${main_target} DESTINATION release)
endforeach(main_src)

# ----------------------------------------------------------------------------
# client-nucleic: 独立进程的推理 client, 只链 libtorch + 系统库,
# 刻意不链 OpenMM/mlpforce —— 跨进程边界只交换共享内存里的 POD 数据,
# 两边 C++ ABI 不同也无所谓。client 自身编译用的 _GLIBCXX_USE_CXX11_ABI
# 由上面的探针给出, 与 libtorch 的构建取值保持一致
# ----------------------------------------------------------------------------
if(LIBTORCH_FOUND)
    # 配置时若 CPATH 带了 libtorch, 它会被记进编译器的隐式头路径,
    # 生成阶段就会丢掉 -isystem, 换一个没设 CPATH 的 shell 再编就找不到 torch/script.h
    list(REMOVE_ITEM CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES
        "${LIBTORCH_INCLUDE_DIR}"
        "${LIBTORCH_INCLUDE_DIR}/torch/csrc/api/include")
    add_executable(client-nucleic
        ${CMAKE_CURRENT_SOURCE_DIR}/src/client-nucleic.cpp)
    target_include_directories(client-nucleic PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    # libtorch 头按 SYSTEM 包含: 第三方头的警告不进我们的编译与 clang-tidy 输出
    target_include_directories(client-nucleic SYSTEM PRIVATE
        ${LIBTORCH_INCLUDE_DIR}
        ${LIBTORCH_INCLUDE_DIR}/torch/csrc/api/include)
    target_compile_options(client-nucleic PRIVATE
        "-D_GLIBCXX_USE_CXX11_ABI=${LIBTORCH_CXX11_ABI}")
    target_link_libraries(client-nucleic PRIVATE
        ${LIBTORCH_LIBRARY} ${LIBTORCH_CPU_LIBRARY} ${LIBC10_LIBRARY}
        Threads::Threads rt ${CMAKE_DL_LIBS})
    # CUDA 版 libtorch: torch_cuda/c10_cuda 必须显式链接且禁止
    # as-needed 丢弃 —— client 不直接引用其符号, 但 CUDA 设备注册依赖
    # 其中的静态初始化, 缺了会在运行时报 CUDA unavailable
    # (与上游 TorchConfig 的链接策略一致)
    if(LIBTORCH_CUDA_LIBRARY AND LIBC10_CUDA_LIBRARY)
        target_link_libraries(client-nucleic PRIVATE
            -Wl,--no-as-needed
            ${LIBTORCH_CUDA_LIBRARY} ${LIBC10_CUDA_LIBRARY}
            -Wl,--as-needed)
    endif()
    # 使用新式 DT_RUNPATH: 老的 DT_RPATH 优先级高于 LD_LIBRARY_PATH,
    # 会堵死用环境变量切换 libtorch 的方式 (旧项目 run.sh 的用法)
    target_link_options(client-nucleic PRIVATE -Wl,--enable-new-dtags)
    set_target_properties(client-nucleic PROPERTIES
        BUILD_RPATH "${LIBTORCH_LIB_DIR}"
        INSTALL_RPATH "${LIBTORCH_LIB_DIR}"
        DISABLE_PRECOMPILE_HEADERS ON)
    install(TARGETS client-nucleic DESTINATION release)
else()
    message(STATUS
        "libtorch not found: skipping client-nucleic "
        "(use -DLIBTORCH_ROOT=/path/to/libtorch to enable)")
endif()
