# ----------------------------------------------------------------------------
# OpenMM-Fragmentation: main 与 torch/Symmetrix 两种模型后端的 client 共用工程,
# 由 BUILD_MAIN / BUILD_TORCH_CLIENT / BUILD_SYMMETRIX_CLIENT 开关隔离依赖。
#
#   cmake -S . -B build/main         -D BUILD_TORCH_CLIENT=OFF  # 只编 main
#   cmake -S . -B build/client-torch -D BUILD_MAIN=OFF          # 只编 torch client
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.12)
project(OpenMMMLP LANGUAGES CXX)

option(BUILD_MAIN "Build main-nucleic, main-protein and main-mm (XML-only OpenMM)" ON)
option(BUILD_TORCH_CLIENT "Build client-nucleic-torch, client-protein-torch and client-protein-merged (libtorch only)" ON)
option(BUILD_SYMMETRIX_CLIENT "Build client-nucleic-symmetrix" OFF)
if(NOT BUILD_MAIN AND NOT BUILD_TORCH_CLIENT AND NOT BUILD_SYMMETRIX_CLIENT)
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

if(BUILD_MAIN)
    list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
    find_package(OpenMM REQUIRED)
endif()

# ----------------------------------------------------------------------------
# main-nucleic / main-protein (各含 -amoeba) / main-mm: XML-only OpenMM 主程序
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

    # 四个入口只差分块方式（核酸 / 蛋白）与外层力场（Amber / AMOEBA），
    # 共用 main-run.h 中的流程
    foreach(_main main-nucleic main-nucleic-amoeba main-protein
            main-protein-amoeba)
        add_executable(${_main} ${CMAKE_CURRENT_SOURCE_DIR}/src/${_main}.cpp)
        target_include_directories(${_main} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_link_libraries(${_main} PRIVATE
            modifyforce Threads::Threads rt ${CMAKE_DL_LIBS})
        if(TARGET OpenMM::OpenMMAmoeba)
            target_link_libraries(${_main} PRIVATE OpenMM::OpenMMAmoeba)
            target_compile_definitions(${_main} PRIVATE OPENMM_HAS_AMOEBA)
        endif()
        if(TARGET modifyforce_cuda)
            target_compile_definitions(${_main} PRIVATE OPENMM_HAS_CUDA)
        endif()
        set_target_properties(${_main} PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
            DISABLE_PRECOMPILE_HEADERS ON)
        target_compile_options(${_main} PRIVATE ${EXTRA_COMPILE_FLAGS})
        target_link_options(${_main} PRIVATE ${EXTRA_COMPILE_FLAGS})
        install(TARGETS ${_main} DESTINATION release)
    endforeach()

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
# client-nucleic-torch / client-protein-torch / client-protein-merged:
# 独立进程的推理 client,
# 只链 libtorch + 系统库,
# 刻意不链 OpenMM/mlpforce —— 跨进程边界只交换共享内存里的 POD 数据,
# 两边 C++ ABI 不同也无所谓
# ----------------------------------------------------------------------------
if(BUILD_TORCH_CLIENT)
    # 定位 libtorch。优先级: -DLIBTORCH_ROOT=... > 环境变量 LIBTORCH_ROOT /
    # TORCH_HOME (沿用旧项目 compile.sh 的约定) > conda 环境里 pip 安装的 torch。
    # 找不到直接报错 —— 不想编 torch client 就 -DBUILD_TORCH_CLIENT=OFF, 不做静默跳过。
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
    # torch client 共用 shm 与片段输入的源码，各自的推理后端不同：
    # client-nucleic-torch 跑单个 MACE 模型，client-protein-torch 按残基类型
    # 逐类跑各自的 HotPP 模型（基础版），client-protein-merged 跑 21 类合成的
    # 一个网络（加速版）
    set(_torch_client_common
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/input_builder.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/shm_os.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/shm_channel.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ipc/shm_client.cpp)
    add_executable(client-nucleic-torch
        ${CMAKE_CURRENT_SOURCE_DIR}/src/client-nucleic-torch.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/torch_inferencer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/torch_inferencer_init.cpp
        ${_torch_client_common})
    add_executable(client-protein-torch
        ${CMAKE_CURRENT_SOURCE_DIR}/src/client-protein-torch.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/protein_inferencer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/protein_common.cpp
        ${_torch_client_common})
    add_executable(client-protein-merged
        ${CMAKE_CURRENT_SOURCE_DIR}/src/client-protein-merged.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/merged_protein_inferencer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/infer/protein_common.cpp
        ${_torch_client_common})
    foreach(_client client-nucleic-torch client-protein-torch
            client-protein-merged)
        target_include_directories(${_client} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src)
        # libtorch 头按 SYSTEM 包含: 第三方头的警告不进我们的编译与 clang-tidy 输出
        target_include_directories(${_client} SYSTEM PRIVATE
            ${LIBTORCH_INCLUDE_DIR}
            ${LIBTORCH_INCLUDE_DIR}/torch/csrc/api/include)
        target_compile_options(${_client} PRIVATE
            "-D_GLIBCXX_USE_CXX11_ABI=${LIBTORCH_CXX11_ABI}")
        target_link_libraries(${_client} PRIVATE
            ${LIBTORCH_LIBRARY} ${LIBTORCH_CPU_LIBRARY} ${LIBC10_LIBRARY}
            Threads::Threads rt ${CMAKE_DL_LIBS})
        # CUDA 版 libtorch: torch_cuda/c10_cuda 必须显式链接且禁止
        # as-needed 丢弃 —— client 不直接引用其符号, 但 CUDA 设备注册依赖
        # 其中的静态初始化, 缺了会在运行时报 CUDA unavailable
        # (与上游 TorchConfig 的链接策略一致)
        if(LIBTORCH_CUDA_LIBRARY AND LIBC10_CUDA_LIBRARY)
            target_link_libraries(${_client} PRIVATE
                -Wl,--no-as-needed
                ${LIBTORCH_CUDA_LIBRARY} ${LIBC10_CUDA_LIBRARY}
                -Wl,--as-needed)
        endif()
        # 使用新式 DT_RUNPATH: 老的 DT_RPATH 优先级高于 LD_LIBRARY_PATH,
        # 会堵死用环境变量切换 libtorch 的方式 (旧项目 run.sh 的用法)
        target_link_options(${_client} PRIVATE -Wl,--enable-new-dtags)
        set_target_properties(${_client} PROPERTIES
            BUILD_RPATH "${LIBTORCH_LIB_DIR}"
            INSTALL_RPATH "${LIBTORCH_LIB_DIR}"
            DISABLE_PRECOMPILE_HEADERS ON)

        install(TARGETS ${_client} DESTINATION release)
    endforeach()

    # client-protein-merged 的 CUDA Graph 要包含 ATen/cuda/CUDAGraph.h，
    # 后者引用 CUDA runtime 的头文件（只用其中的类型，不链接 cudart）。
    # 只看 cuda_runtime_api.h 是否存在不够：pip 的 nvidia-cuda-runtime 包缺
    # crt/host_defines.h 等依赖。因此对每个候选目录实际编译一次包含
    # CUDAGraph.h 的探测源码，取第一个通过的；都不通过或 libtorch 不带 CUDA
    # 时不录图，每步直接计算。可用 -DPROTEIN_CUDA_INCLUDE_DIR=... 指定首选目录；
    # 其次是 CMAKE_INCLUDE_PATH 的各项、CMAKE_PREFIX_PATH 各项下的 include
    # （CMake 变量与同名环境变量）以及标准搜索在系统目录中找到的目录，再依次
    # 是各 CUDA 环境变量与常见位置。这些路径逐项列出、逐项探测：find_path 只
    # 返回第一个含 cuda_runtime_api.h 的目录，若它恰好不完整（如 pip 的头文件
    # 排在完整 Toolkit 前面），后面的目录就没有机会
    set(PROTEIN_CUDA_INCLUDE_DIR "" CACHE PATH
        "CUDA runtime headers for the client-protein-merged CUDA graph")
    set(_protein_cuda_graph_dir "")
    if(LIBTORCH_CUDA_LIBRARY AND LIBC10_CUDA_LIBRARY)
        get_filename_component(_torch_site "${LIBTORCH_ROOT}" DIRECTORY)
        file(TO_CMAKE_PATH "$ENV{CMAKE_INCLUDE_PATH}" _env_include_path)
        file(TO_CMAKE_PATH "$ENV{CMAKE_PREFIX_PATH}" _env_prefix_path)
        set(_search_dirs ${CMAKE_INCLUDE_PATH} ${_env_include_path})
        foreach(_prefix IN LISTS CMAKE_PREFIX_PATH _env_prefix_path)
            list(APPEND _search_dirs "${_prefix}/include")
        endforeach()
        # 每次 configure 重新搜索，不沿用上次缓存的结果；上面已列出的路径之外，
        # 它只补上系统目录中的命中
        unset(PROTEIN_CUDA_SEARCHED_INCLUDE_DIR CACHE)
        find_path(PROTEIN_CUDA_SEARCHED_INCLUDE_DIR cuda_runtime_api.h)
        set(_candidates
            "${PROTEIN_CUDA_INCLUDE_DIR}"
            ${_search_dirs}
            "${PROTEIN_CUDA_SEARCHED_INCLUDE_DIR}"
            "${CUDAToolkit_ROOT}/include"
            "$ENV{CUDAToolkit_ROOT}/include"
            "$ENV{CUDA_HOME}/include"
            "$ENV{CUDA_PATH}/include"
            "$ENV{CONDA_PREFIX}/targets/x86_64-linux/include"
            "${_torch_site}/nvidia/cuda_runtime/include"
            /usr/local/cuda/include)
        set(_probe_dir "${CMAKE_CURRENT_BINARY_DIR}/protein_cuda_graph_probe")
        file(WRITE "${_probe_dir}/probe.cpp"
            "#include <ATen/cuda/CUDAGraph.h>\n"
            "void probe() { at::cuda::CUDAGraph graph; graph.replay(); }\n")
        # 只编译不链接：探测的是头文件是否齐全
        set(_saved_target_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
        set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
        set(_tried "")
        foreach(_dir IN LISTS _candidates)
            if(_dir STREQUAL "" OR _dir STREQUAL "/include" OR
               _dir MATCHES "-NOTFOUND$" OR
               NOT EXISTS "${_dir}/cuda_runtime_api.h")
                continue()
            endif()
            get_filename_component(_dir "${_dir}" REALPATH)
            if(_dir IN_LIST _tried)
                continue()
            endif()
            list(APPEND _tried "${_dir}")
            unset(_probe_ok CACHE)
            unset(_probe_ok)
            try_compile(_probe_ok "${_probe_dir}/build"
                SOURCES "${_probe_dir}/probe.cpp"
                CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${LIBTORCH_INCLUDE_DIR};${LIBTORCH_INCLUDE_DIR}/torch/csrc/api/include;${_dir}"
                COMPILE_DEFINITIONS "-D_GLIBCXX_USE_CXX11_ABI=${LIBTORCH_CXX11_ABI}"
                CXX_STANDARD 20
                OUTPUT_VARIABLE _probe_log)
            if(_probe_ok)
                set(_protein_cuda_graph_dir "${_dir}")
                break()
            endif()
            string(REGEX MATCH "fatal error: [^\n]*" _probe_error "${_probe_log}")
            message(STATUS "client-protein-merged CUDA graph: ${_dir} "
                "does not compile CUDAGraph.h (${_probe_error})")
        endforeach()
        set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_saved_target_type}")
    endif()
    if(_protein_cuda_graph_dir)
        target_include_directories(client-protein-merged SYSTEM PRIVATE
            "${_protein_cuda_graph_dir}")
        target_compile_definitions(client-protein-merged PRIVATE
            PROTEIN_CUDA_GRAPH)
        message(STATUS "client-protein-merged CUDA graph: enabled "
            "(CUDA runtime headers in ${_protein_cuda_graph_dir})")
    else()
        message(STATUS "client-protein-merged CUDA graph: disabled "
            "(CPU-only libtorch or no usable CUDA runtime headers; "
            "set CUDA_HOME or -DPROTEIN_CUDA_INCLUDE_DIR to a CUDA toolkit)")
    endif()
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
