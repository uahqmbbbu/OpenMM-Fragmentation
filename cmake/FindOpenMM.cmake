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

    message(STATUS "Found OpenMM: ${OpenMM_LIBRARY} (Version ${OpenMM_VERSION})")
endif()
