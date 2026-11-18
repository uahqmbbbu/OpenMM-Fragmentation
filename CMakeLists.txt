# ----------------------------------------------------------------------------
# OpenMM-Fragmentation: main、libtorch/AMOEBA/Symmetrix client 共用工程,
# 由 BUILD_MAIN / BUILD_CLIENT / BUILD_AMOEBA_CLIENT / BUILD_SYMMETRIX_CLIENT
# 开关隔离依赖。
#
#   cmake -S . -B build/main   -D BUILD_CLIENT=OFF   # 只编 main
#   cmake -S . -B build/client -D BUILD_MAIN=OFF     # 只编 libtorch client
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.12)
project(OpenMMMLP LANGUAGES CXX)

option(BUILD_MAIN "Build main-nucleic and main-mm (XML-only OpenMM)" ON)
option(BUILD_CLIENT "Build client-nucleic (libtorch only)" ON)
option(BUILD_SYMMETRIX_CLIENT "Build client-nucleic-symmetrix" OFF)
option(BUILD_AMOEBA_CLIENT "Build client-amoeba (OpenMM AMOEBA)" OFF)
if(NOT BUILD_MAIN AND NOT BUILD_CLIENT AND NOT BUILD_SYMMETRIX_CLIENT AND
   NOT BUILD_AMOEBA_CLIENT)
    message(FATAL_ERROR "nothing to build: all client options are OFF")
endif()

# 设置C++标准
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(APPLE)
    set (CMAKE_INSTALL_NAME_DIR "@rpath")
    set (EXTRA_COMPILE_FLAGS "-msse2 -stdlib=libc++")
endif(APPLE)

find_package(Threads REQUIRED)

if(BUILD_MAIN OR BUILD_AMOEBA_CLIENT)
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
    find_package(OpenMM REQUIRED)
endif()

# ----------------------------------------------------------------------------
# main-nucleic / main-mm: XML-only OpenMM 主程序
# ----------------------------------------------------------------------------
if(BUILD_MAIN)
    add_library(modifyforce STATIC
        src/ipc/shm_os.cpp
        src/ipc/shm_channel.cpp
        src/ipc/shm_server.cpp
        src/openmmapi/ModMM.cpp
        src/openmmapi/ModMMImpl.cpp
        src/openmmapi/ModMLP.cpp
        src/openmmapi/ModMLPImpl.cpp
        src/openmmapi/ModNonbonded.cpp
        src/openmmapi/ModNonbondedImpl.cpp
        src/openmmapi/ModAmoeba.cpp
        src/openmmapi/ModAmoebaImpl.cpp
        src/platforms/reference/ReferenceModMMKernel.cpp
        src/platforms/reference/ReferenceSoluteContext.cpp
        src/platforms/reference/ReferenceModMLPKernel.cpp
        src/platforms/reference/ReferenceModNonbondedKernel.cpp
        src/platforms/reference/ReferenceModAmoebaKernel.cpp
        src/platforms/common/ModNonbondedSetup.cpp
        src/platforms/common/ModAmoebaSetup.cpp
        src/platforms/common/SoluteContext.cpp
        src/platforms/reference/ReferenceModAmoebaKernelCompute.cpp
        src/platforms/reference/ReferenceModAmoebaLocalFrame.cpp
        src/platforms/reference/ReferenceModAmoebaElectrostatic.cpp
        src/platforms/reference/ReferenceModAmoebaVdw.cpp
        src/platforms/reference/ReferenceModifyKernelFactory.cpp)
    set_target_properties(modifyforce PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(TARGET OpenMM::OpenMMCUDA)
        add_library(modifyforce_cuda SHARED
            src/platforms/cuda/CudaModifyCommon.cpp
            src/platforms/cuda/CudaAtomMapping.cpp
            src/platforms/cuda/CudaTransferKernels.cpp
            src/platforms/cuda/CudaSoluteContext.cpp
            src/platforms/cuda/CudaModMMKernel.cpp
            src/platforms/cuda/CudaModMLPKernel.cpp
            src/platforms/cuda/CudaModNonbondedKernel.cpp
            src/platforms/cuda/CudaModNonbondedKernelInit.cpp
            src/platforms/cuda/CudaModAmoebaKernel.cpp
            src/platforms/cuda/CudaModAmoebaKernelInit.cpp
            src/platforms/cuda/CudaModAmoebaSources.cpp
            src/platforms/cuda/CudaModifyKernelFactory.cpp)
        target_include_directories(modifyforce_cuda PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/openmmapi/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(modifyforce_cuda PRIVATE
            modifyforce OpenMM::OpenMMCUDA)
        set_target_properties(modifyforce_cuda PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN")
        install(TARGETS modifyforce_cuda DESTINATION release)
        message(STATUS "ModifyForce CUDA kernels: enabled")
    else()
        message(STATUS "ModifyForce CUDA kernels: disabled (OpenMMCUDA or cuda.h not found)")
    endif()
    target_include_directories(modifyforce PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src/openmmapi/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(modifyforce PUBLIC OpenMM::OpenMM)
    if(TARGET OpenMM::OpenMMAmoeba)
        target_link_libraries(modifyforce PUBLIC OpenMM::OpenMMAmoeba)
    endif()

    add_executable(main-nucleic ${CMAKE_CURRENT_SOURCE_DIR}/src/main-nucleic.cpp)
    target_include_directories(main-nucleic PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(main-nucleic PRIVATE
        modifyforce Threads::Threads rt ${CMAKE_DL_LIBS})
    if(TARGET OpenMM::OpenMMAmoeba)
        target_link_libraries(main-nucleic PRIVATE OpenMM::OpenMMAmoeba)
        target_compile_definitions(main-nucleic PRIVATE OPENMM_HAS_AMOEBA)
    endif()
    if(TARGET modifyforce_cuda)
        target_compile_definitions(main-nucleic PRIVATE OPENMM_HAS_CUDA)
    endif()
    set_target_properties(main-nucleic PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
        DISABLE_PRECOMPILE_HEADERS ON)
    target_compile_options(main-nucleic PRIVATE ${EXTRA_COMPILE_FLAGS})
    target_link_options(main-nucleic PRIVATE ${EXTRA_COMPILE_FLAGS})
    install(TARGETS main-nucleic DESTINATION release)

    add_executable(main-nucleic-amoeba
        ${CMAKE_CURRENT_SOURCE_DIR}/src/main-nucleic-amoeba.cpp)
    target_include_directories(main-nucleic-amoeba PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(main-nucleic-amoeba PRIVATE
        modifyforce Threads::Threads rt ${CMAKE_DL_LIBS})
    if(TARGET OpenMM::OpenMMAmoeba)
        target_link_libraries(main-nucleic-amoeba PRIVATE OpenMM::OpenMMAmoeba)
        target_compile_definitions(main-nucleic-amoeba PRIVATE OPENMM_HAS_AMOEBA)
    endif()
    if(TARGET modifyforce_cuda)
        target_compile_definitions(main-nucleic-amoeba PRIVATE OPENMM_HAS_CUDA)
    endif()
    set_target_properties(main-nucleic-amoeba PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
        DISABLE_PRECOMPILE_HEADERS ON)
    target_compile_options(main-nucleic-amoeba PRIVATE ${EXTRA_COMPILE_FLAGS})
    target_link_options(main-nucleic-amoeba PRIVATE ${EXTRA_COMPILE_FLAGS})
    install(TARGETS main-nucleic-amoeba DESTINATION release)

    add_executable(main-mm ${CMAKE_CURRENT_SOURCE_DIR}/src/main-mm.cpp)
    target_include_directories(main-mm PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(main-mm PRIVATE
        OpenMM::OpenMM Threads::Threads rt ${CMAKE_DL_LIBS})
    if(TARGET OpenMM::OpenMMAmoeba)
        target_link_libraries(main-mm PRIVATE OpenMM::OpenMMAmoeba)
        target_compile_definitions(main-mm PRIVATE OPENMM_HAS_AMOEBA)
    endif()
    set_target_properties(main-mm PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
        DISABLE_PRECOMPILE_HEADERS ON)
    target_compile_options(main-mm PRIVATE ${EXTRA_COMPILE_FLAGS})
    target_link_options(main-mm PRIVATE ${EXTRA_COMPILE_FLAGS})
    install(TARGETS main-mm DESTINATION release)
endif()

# ----------------------------------------------------------------------------
# client-amoeba: 独立进程的 OpenMM AMOEBA 能量/力 client
# ----------------------------------------------------------------------------
if(BUILD_AMOEBA_CLIENT)
    if(NOT TARGET OpenMM::OpenMMAmoeba)
        message(FATAL_ERROR "client-amoeba requires the OpenMM AMOEBA library")
    endif()
    add_executable(client-amoeba
        src/client-amoeba.cpp
        src/ipc/shm_os.cpp
        src/ipc/shm_channel.cpp
        src/ipc/shm_client.cpp)
    target_include_directories(client-amoeba PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(client-amoeba PRIVATE OPENMM_HAS_AMOEBA)
    target_link_libraries(client-amoeba PRIVATE
        OpenMM::OpenMM OpenMM::OpenMMAmoeba
        Threads::Threads rt ${CMAKE_DL_LIBS})
    set_target_properties(client-amoeba PROPERTIES
        BUILD_RPATH "$ORIGIN"
        INSTALL_RPATH "$ORIGIN"
        DISABLE_PRECOMPILE_HEADERS ON)
    target_compile_options(client-amoeba PRIVATE ${EXTRA_COMPILE_FLAGS})
    target_link_options(client-amoeba PRIVATE ${EXTRA_COMPILE_FLAGS})
    install(TARGETS client-amoeba DESTINATION release)
endif()

# ----------------------------------------------------------------------------
# client-nucleic: 独立进程的推理 client, 只链 libtorch + 系统库,
# 刻意不链 OpenMM/mlpforce —— 跨进程边界只交换共享内存里的 POD 数据,
# 两边 C++ ABI 不同也无所谓
# ----------------------------------------------------------------------------
if(BUILD_CLIENT)
    # 定位 libtorch。优先级: -DLIBTORCH_ROOT=... > 环境变量 LIBTORCH_ROOT /
    # TORCH_HOME (沿用旧项目 compile.sh 的约定) > conda 环境里 pip 安装的 torch。
    # 找不到直接报错 —— 不想编 client 就 -DBUILD_CLIENT=OFF, 不做静默跳过。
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
    if(NOT (LIBTORCH_INCLUDE_DIR AND LIBTORCH_LIBRARY AND
            LIBTORCH_CPU_LIBRARY AND LIBC10_LIBRARY))
        message(FATAL_ERROR
            "libtorch not found: pass -DLIBTORCH_ROOT=/path/to/libtorch "
            "or set LIBTORCH_ROOT / TORCH_HOME")
    endif()
    get_filename_component(LIBTORCH_LIB_DIR "${LIBTORCH_LIBRARY}" DIRECTORY)

    # 探测该 libtorch 的 _GLIBCXX_USE_CXX11_ABI 构建取值: 官方压缩包有
    # cxx11 (=1) / pre-cxx11 (=0) 两种, pip/conda 的 torch 常为 0; client 与
    # 之不一致会在链接时报一堆 std::__cxx11 符号 undefined。
    # 可 -DLIBTORCH_CXX11_ABI=0/1 手动覆盖。
    set(LIBTORCH_CXX11_ABI "" CACHE STRING
        "_GLIBCXX_USE_CXX11_ABI of libtorch (auto-detected if empty)")

    # 换过 libtorch 后, 上次自动探测的结果作废, 重新探测
    # (用户显式 -D 指定的值与自动探测结果不同时, 尊重用户值)
    if(DEFINED _LIBTORCH_ABI_PROBE_LIB AND
       NOT _LIBTORCH_ABI_PROBE_LIB STREQUAL LIBTORCH_CPU_LIBRARY AND
       LIBTORCH_CXX11_ABI STREQUAL _LIBTORCH_CXX11_ABI_AUTO)
        set(LIBTORCH_CXX11_ABI "")
    endif()

    if(LIBTORCH_CXX11_ABI STREQUAL "")
        set(_abi "")
        # 判据一: pip/conda 的 torch 包, 直接问 python, 是最权威的答案
        get_filename_component(_torch_parent "${LIBTORCH_ROOT}" DIRECTORY)
        if(EXISTS "${LIBTORCH_ROOT}/version.py")
            find_program(_python_exe NAMES python python3
                HINTS "$ENV{CONDA_PREFIX}/bin")
            if(_python_exe)
                execute_process(
                    COMMAND ${_python_exe} -c
                        "import sys; sys.path.insert(0, '${_torch_parent}'); import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))"
                    OUTPUT_VARIABLE _py_abi
                    RESULT_VARIABLE _py_abi_result
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET TIMEOUT 120)
                if(_py_abi_result EQUAL 0 AND _py_abi MATCHES "^[01]$")
                    set(_abi ${_py_abi})
                endif()
            endif()
        endif()
        # 判据二: nm 检查判别符号 c10::ivalue::ConstantString::create(std::string)。
        # 新 ABI 下修饰名带 __cxx11, 旧 ABI 下缩写为 Ss, 二者必居其一。
        # (不能只看全库有没有 __cxx11 符号: 旧 ABI 的 torch 内嵌的第三方
        # 静态库可能漏出个别 __cxx11 符号, 会误判)
        if(_abi STREQUAL "")
            find_program(NM_EXECUTABLE nm)
            if(NM_EXECUTABLE)
                execute_process(
                    COMMAND ${NM_EXECUTABLE} -D --defined-only
                            "${LIBTORCH_CPU_LIBRARY}"
                    COMMAND grep -m1 -E "ConstantString6createE(NSt7__cxx11|Ss)"
                    OUTPUT_VARIABLE _abi_symbol
                    RESULT_VARIABLE _grep_result
                    ERROR_QUIET)
                if(_grep_result EQUAL 0)
                    if(_abi_symbol MATCHES "__cxx11")
                        set(_abi 1)
                    else()
                        set(_abi 0)
                    endif()
                endif()
            endif()
        endif()
        if(_abi STREQUAL "")
            set(_abi 1)
            message(STATUS "libtorch ABI probe failed: assuming "
                "_GLIBCXX_USE_CXX11_ABI=1 (override with -DLIBTORCH_CXX11_ABI=0)")
        endif()
        set(LIBTORCH_CXX11_ABI "${_abi}" CACHE STRING "" FORCE)
        set(_LIBTORCH_CXX11_ABI_AUTO "${_abi}" CACHE INTERNAL "")
        set(_LIBTORCH_ABI_PROBE_LIB "${LIBTORCH_CPU_LIBRARY}" CACHE INTERNAL "")
    endif()
    message(STATUS "libtorch: ${LIBTORCH_ROOT} "
        "(_GLIBCXX_USE_CXX11_ABI=${LIBTORCH_CXX11_ABI})")

    # 配置时若 CPATH 带了 libtorch, 它会被记进编译器的隐式头路径,
    # 生成阶段就会丢掉 -isystem, 换一个没设 CPATH 的 shell 再编就找不到 torch/script.h
    list(REMOVE_ITEM CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES
        "${LIBTORCH_INCLUDE_DIR}"
        "${LIBTORCH_INCLUDE_DIR}/torch/csrc/api/include")
    add_executable(client-nucleic
        ${CMAKE_CURRENT_SOURCE_DIR}/src/client-nucleic.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/input_builder.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/torch_inferencer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/torch_inferencer_init.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/shm_os.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/shm_channel.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/shm_client.cpp)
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
endif()

# ----------------------------------------------------------------------------
# client-nucleic-symmetrix: 独立的 Symmetrix/Kokkos 推理 client
# ----------------------------------------------------------------------------
if(BUILD_SYMMETRIX_CLIENT)
    if(CMAKE_VERSION VERSION_LESS 3.27)
        message(FATAL_ERROR "Symmetrix client requires CMake >= 3.27")
    endif()
    set(SYMMETRIX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../symmetrix-xl" CACHE PATH
        "Path to the symmetrix-xl source checkout")
    set(SYMMETRIX_KOKKOS_ARCH "" CACHE STRING
        "Kokkos GPU architecture, for example AMPERE86")
    set(SYMMETRIX_CUDA_ARCHITECTURES "" CACHE STRING
        "CUDA architecture number, for example 86")
    if(NOT EXISTS "${SYMMETRIX_ROOT}/libsymmetrix/CMakeLists.txt")
        message(FATAL_ERROR
            "libsymmetrix not found under SYMMETRIX_ROOT=${SYMMETRIX_ROOT}")
    endif()
    if(SYMMETRIX_KOKKOS_ARCH STREQUAL "" OR
       SYMMETRIX_CUDA_ARCHITECTURES STREQUAL "")
        message(FATAL_ERROR
            "Set SYMMETRIX_KOKKOS_ARCH and SYMMETRIX_CUDA_ARCHITECTURES, for example AMPERE86 and 86")
    endif()

    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES "${SYMMETRIX_CUDA_ARCHITECTURES}" CACHE STRING
        "CUDA architectures for the Symmetrix client" FORCE)
    enable_language(CUDA)
    set(Kokkos_ENABLE_CUDA ON CACHE BOOL "" FORCE)
    set("Kokkos_ARCH_${SYMMETRIX_KOKKOS_ARCH}" ON CACHE BOOL "" FORCE)
    set(SYMMETRIX_SPHERICART_CUDA ON CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_TPL_CUBLAS ON CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_ALL_COMPONENTS OFF CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_COMPONENT_BATCHED ON CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_COMPONENT_BLAS ON CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_COMPONENT_LAPACK OFF CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_COMPONENT_GRAPH OFF CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_COMPONENT_SPARSE OFF CACHE BOOL "" FORCE)
    set(KokkosKernels_ENABLE_COMPONENT_ODE OFF CACHE BOOL "" FORCE)
    add_subdirectory(
        "${SYMMETRIX_ROOT}/libsymmetrix"
        "${CMAKE_CURRENT_BINARY_DIR}/libsymmetrix")

    add_executable(client-nucleic-symmetrix
        src/client-nucleic-symmetrix.cpp
        src/infer/input_builder.cpp
        src/infer/symmetrix_inferencer.cpp
        src/ipc/shm_os.cpp
        src/ipc/shm_channel.cpp
        src/ipc/shm_client.cpp)
    target_include_directories(client-nucleic-symmetrix PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(client-nucleic-symmetrix PRIVATE
        symmetrix Kokkos::kokkos Kokkos::kokkoskernels
        Threads::Threads rt ${CMAKE_DL_LIBS})
    target_link_options(client-nucleic-symmetrix PRIVATE -Wl,--enable-new-dtags)
    set_target_properties(client-nucleic-symmetrix PROPERTIES
        BUILD_RPATH "$ORIGIN;$ENV{CONDA_PREFIX}/lib;$ENV{CONDA_PREFIX}/targets/x86_64-linux/lib"
        INSTALL_RPATH "$ORIGIN;$ENV{CONDA_PREFIX}/lib;$ENV{CONDA_PREFIX}/targets/x86_64-linux/lib"
        DISABLE_PRECOMPILE_HEADERS ON)
    install(TARGETS client-nucleic-symmetrix DESTINATION release)
endif()
