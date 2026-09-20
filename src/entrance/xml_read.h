#ifndef ENTRANCE_XML_READ_H_
#define ENTRANCE_XML_READ_H_

#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include <openmm/Context.h>
#include <openmm/Integrator.h>
#include <openmm/State.h>
#include <openmm/System.h>
#include <openmm/serialization/XmlSerializer.h>

// OpenMM::System 不可安全地按值拷贝 (Force 指针浅复制), 一律以 unique_ptr 移交所有权.
inline auto GetSystemFromXMLString(const std::string &system_xml)
    -> std::unique_ptr<OpenMM::System> {
    std::istringstream in(system_xml);
    std::unique_ptr<OpenMM::System> system(
        OpenMM::XmlSerializer::deserialize<OpenMM::System>(in));
    std::cout << "Read Python setup system." << std::endl;
    return system;
}

inline auto GetSystemFromXML(const std::string &system_file)
    -> std::unique_ptr<OpenMM::System> {
    std::ifstream in(system_file);
    if (!in) {
        throw std::runtime_error("ERROR: System XML not opened!");
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    return GetSystemFromXMLString(buffer.str());
}

inline auto GetIntegratorFromXMLString(const std::string &integrator_xml)
    -> std::unique_ptr<OpenMM::Integrator> {
    std::istringstream in(integrator_xml);
    std::unique_ptr<OpenMM::Integrator> integrator(
        OpenMM::XmlSerializer::deserialize<OpenMM::Integrator>(in));
    std::cout << "Read Python setup integrator." << std::endl;
    return integrator;
}

inline auto GetIntegratorFromXML(const std::string &integrator_file)
    -> std::unique_ptr<OpenMM::Integrator> {
    std::ifstream in(integrator_file);
    if (!in) {
        throw std::runtime_error("ERROR: Integrator XML not opened!");
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    return GetIntegratorFromXMLString(buffer.str());
}

inline auto GetStateFromXMLString(const std::string &state_xml)
    -> std::unique_ptr<OpenMM::State> {
    std::istringstream in(state_xml);
    std::unique_ptr<OpenMM::State> state(
        OpenMM::XmlSerializer::deserialize<OpenMM::State>(in));
    std::cout << "Read Python setup initial state." << std::endl;
    return state;
}

inline auto GetStateFromXML(const std::string &state_file)
    -> std::unique_ptr<OpenMM::State> {
    std::ifstream in(state_file);
    if (!in) {
        throw std::runtime_error("ERROR: State XML not opened!");
    }
    std::stringstream buffer;
    buffer << in.rdbuf();
    return GetStateFromXMLString(buffer.str());
}

inline auto ApplyStateFromXML(const std::string &state_file,
                              OpenMM::Context &context) -> void {
    std::unique_ptr<OpenMM::State> init_state = GetStateFromXML(state_file);
    context.setState(*init_state);
    std::cout << "Read Python setup initial state and apply to context."
              << std::endl;
}

#endif // ENTRANCE_XML_READ_H_
