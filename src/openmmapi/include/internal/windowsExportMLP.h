#pragma once
#ifndef OPENMM_WINDOWSEXPORTMLP_H_
#define OPENMM_WINDOWSEXPORTMLP_H_

#ifdef _MSC_VER
// We don't want to hear about how sprintf is "unsafe".
#pragma warning(disable : 4996)
// Keep MS VC++ quiet about lack of dll export of private members.
#pragma warning(disable : 4251)
#if defined(MLP_BUILDING_SHARED_LIBRARY)
#define OPENMM_EXPORT_MLP __declspec(dllexport)
#elif defined(MLP_BUILDING_STATIC_LIBRARY) ||                              \
    defined(MLP_USE_STATIC_LIBRARIES)
#define OPENMM_EXPORT_MLP
#else
#define OPENMM_EXPORT_MLP                                                  \
    __declspec(dllimport) // i.e., a client of a shared library
#endif
#else
#define OPENMM_EXPORT_MLP // Linux, Mac
#endif

#endif
