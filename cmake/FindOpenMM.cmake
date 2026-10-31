# OpenMMConfig.cmake
find_path(OpenMM_INCLUDE_DIR
    NAMES OpenMM.h openmm/OpenMM.h
    HINTS
        $ENV{CONDA_PREFIX}/include
    PATH_SUFFIXES
        openmm
)

find_library(OpenMM_LIBRARY
    NAMES OpenMM
    HINTS $ENV{CONDA_PREFIX}/lib
)

find_library(OpenMMAmoeba_LIBRARY
    NAMES OpenMMAmoeba
    HINTS $ENV{CONDA_PREFIX}/lib
)

find_library(OpenMMDrude_LIBRARY
    NAMES OpenMMDrude
    HINTS $ENV{CONDA_PREFIX}/lib
)

find_library(OpenMMCUDA_LIBRARY
    NAMES OpenMMCUDA
    HINTS $ENV{CONDA_PREFIX}/lib
)

find_path(OpenMM_CUDA_INCLUDE_DIR
    NAMES cuda.h
    HINTS ${CUDAToolkit_ROOT} $ENV{CUDAToolkit_ROOT} $ENV{CUDA_HOME} $ENV{CUDA_PATH}
    PATH_SUFFIXES include targets/x86_64-linux/include
)

set(OpenMM_LIBRARIES
    ${OpenMM_LIBRARY}
    ${OpenMMAmoeba_LIBRARY}
    ${OpenMMDrude_LIBRARY}
)

set(OpenMM_INCLUDE_DIRS ${OpenMM_INCLUDE_DIR})

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(OpenMM DEFAULT_MSG
    OpenMM_LIBRARY
    OpenMM_INCLUDE_DIR
)

if(OpenMM_FOUND)
    set(OpenMM_VERSION 8.4.0)

    # IMPORTED target
    add_library(OpenMM::OpenMM UNKNOWN IMPORTED)
    set_target_properties(OpenMM::OpenMM PROPERTIES
        IMPORTED_LOCATION "${OpenMM_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${OpenMM_INCLUDE_DIRS}"
    )

    # AMOEBA/Drude 插件库: Force 类定义与 XML 序列化代理在
    # libOpenMMAmoeba / libOpenMMDrude 里, 用到时链对应 target
    foreach(_plugin Amoeba Drude)
        if(OpenMM${_plugin}_LIBRARY)
            add_library(OpenMM::OpenMM${_plugin} UNKNOWN IMPORTED)
            set_target_properties(OpenMM::OpenMM${_plugin} PROPERTIES
                IMPORTED_LOCATION "${OpenMM${_plugin}_LIBRARY}"
                INTERFACE_LINK_LIBRARIES OpenMM::OpenMM)
        endif()
    endforeach()

    if(OpenMMCUDA_LIBRARY AND OpenMM_CUDA_INCLUDE_DIR)
        add_library(OpenMM::OpenMMCUDA UNKNOWN IMPORTED)
        set_target_properties(OpenMM::OpenMMCUDA PROPERTIES
            IMPORTED_LOCATION "${OpenMMCUDA_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${OpenMM_INCLUDE_DIRS};${OpenMM_CUDA_INCLUDE_DIR}"
            INTERFACE_LINK_LIBRARIES OpenMM::OpenMM)
    endif()

    message(STATUS "Found OpenMM: ${OpenMM_LIBRARY} (Version ${OpenMM_VERSION})")
endif()
