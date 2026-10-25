#pragma once
// Tinker 文件 (xyz + prm/key) 路径的体系构建, 走 OpenMM 8.4+ 的
// openmm.app.TinkerFiles, 仅支持 AMOEBA 力场. 与 build_system.h 的
// PDB/Amber 路径平行, 主流程通过 extra_source 挂在同一个内嵌解释器上,
// 复用其中的 _finish (barostat/积分器/序列化).
//
// -s 约定见 enter_amoeba.h: 拓扑 pdb + tinker xyz + 一个或多个 prm/key.

#include <string>
#include <utility>
#include <vector>

#include "build_system.h"
#include "inp.h"
#include "util.h"

// TinkerFiles 驱动脚本, 作为 EmbeddedPython 的 extra_source 加载.
inline const char kTinkerDriverSource[] = R"PY(
def _parse_tinker_options(CONFIG):
    from openmm.app import NoCutoff, PME
    methods = {"nocutoff": NoCutoff, "pme": PME}
    nonbonded_name = CONFIG["nonbonded"].lower()
    if nonbonded_name not in methods:
        raise ValueError("AMOEBA only supports nocutoff or pme: " +
                         CONFIG["nonbonded"])
    if nonbonded_name == "pme" and not int(CONFIG["pbc"]):
        raise ValueError("pme requires pbc = 1")
    kwargs = {"nonbondedMethod": methods[nonbonded_name]}
    if nonbonded_name == "pme":
        kwargs["nonbondedCutoff"] = float(CONFIG["cutoff"])
        if CONFIG.get("vdwcutoff"):
            kwargs["vdwCutoff"] = float(CONFIG["vdwcutoff"])
    polarization = CONFIG.get("polarization")
    if polarization:
        name = polarization.lower()
        if name not in ("mutual", "direct", "extrapolated"):
            raise ValueError("Unknown polarization mode: " + polarization)
        kwargs["polarization"] = name
    if CONFIG.get("mutualinducedtargetepsilon"):
        kwargs["mutualInducedTargetEpsilon"] = \
            float(CONFIG["mutualinducedtargetepsilon"])
    if CONFIG.get("ewalderrortolerance"):
        kwargs["ewaldErrorTolerance"] = float(CONFIG["ewalderrortolerance"])
    return kwargs

def build_tinker_main(CONFIG):
    from openmm.app import TinkerFiles
    from openmm.vec3 import Vec3

    box = None
    if int(CONFIG["pbc"]):
        size = float(CONFIG["boxsize"])
        box = (Vec3(size, 0, 0), Vec3(0, size, 0), Vec3(0, 0, size))
    tinker = TinkerFiles(CONFIG["xyz"], CONFIG["prm"],
                         periodicBoxVectors=box)
    system = tinker.createSystem(**_parse_tinker_options(CONFIG))
    return _finish(system, CONFIG, tinker.getPositions())
)PY";

// 从解析后的 inp 选项生成 BuildSetup (Tinker/AMOEBA 版), 缺键时抛出异常.
// 与 BuildSetupFromInp 的差异: 不需要 ff; nonbonded 只允许 nocutoff/pme;
// 多一组 AMOEBA 可选透传键.
inline auto BuildTinkerSetupFromInp(const InpOptions &inp) -> BuildSetup {
    BuildSetup setup;

    setup.options["pbc"] = inp.GetOne("pdc", inp.GetOne("pbc", "0"));
    setup.options["boxsize"] = inp.GetOne("boxsize", "8.0");
    setup.options["nonbonded"] = inp.GetOne("nonbonded", "pme");
    const std::string nonbonded = ToLower(setup.options["nonbonded"]);
    if (nonbonded == "pme") {
        if (!inp.Has("cutoff")) {
            throw std::runtime_error(
                "ERROR: cutoff is required when nonbonded = pme");
        }
        setup.options["cutoff"] = inp.GetOne("cutoff");
    } else if (nonbonded == "nocutoff") {
        setup.options["cutoff"] = inp.GetOne("cutoff", "0");
    } else {
        throw std::runtime_error(
            "ERROR: AMOEBA only supports nonbonded = nocutoff or pme: " +
            setup.options["nonbonded"]);
    }
    setup.options["pressure"] = inp.GetOne("pressure", "0");

    const char *required_keys[] = {"dt", "temperature", "friction"};
    for (const char *key : required_keys) {
        if (!inp.Has(key)) {
            throw std::runtime_error(
                std::string("ERROR: missing key in inp file: ") + key);
        }
        setup.options[key] = inp.GetOne(key);
    }

    // AMOEBA 可选参数, 仅在 inp 中给出时透传给 createSystem
    const char *passthrough_keys[] = {"polarization",
                                      "mutualinducedtargetepsilon",
                                      "ewalderrortolerance", "vdwcutoff"};
    for (const char *key : passthrough_keys) {
        if (inp.Has(key)) { setup.options[key] = inp.GetOne(key); }
    }
    return setup;
}

// 启动一次内嵌 Python 会话, 运行 TinkerFiles 入口, prm/key 可以有多个.
inline auto BuildXmlsFromTinker(const BuildSetup &setup,
                                const std::string &xyz_file,
                                const std::vector<std::string> &prm_files)
    -> BuiltXmls {
    EmbeddedPython python(FindPythonHome(setup.pyhome), kTinkerDriverSource);
    const PyObj config = BuildPairsDict({{"xyz", xyz_file}});
    SetDictItem(config.get(), "platform", setup.platform_name);
    for (const auto &option : setup.options) {
        SetDictItem(config.get(), option.first.c_str(), option.second);
    }

    auto prm_count = static_cast<Py_ssize_t>(prm_files.size());
    const PyObj prm_list(PyList_New(prm_count));
    if (!prm_list) {
        throw std::runtime_error("ERROR: failed to create Python list");
    }
    for (Py_ssize_t i = 0; i < prm_count; ++i) {
        PyObj item = MakePyString(prm_files[static_cast<size_t>(i)]);
        if (PyList_SetItem(prm_list.get(), i, item.get()) != 0) {
            throw std::runtime_error("ERROR: failed to set prm item");
        }
        [[maybe_unused]] PyObject *released = item.release();
    }
    if (PyDict_SetItemString(config.get(), "prm", prm_list.get()) != 0) {
        throw std::runtime_error("ERROR: failed to set config item: prm");
    }

    const PyObj ret = python.Call("build_tinker_main", config.get());
    if (!PyDict_Check(ret.get())) {
        throw std::runtime_error("ERROR: build_tinker_main returned non-dict");
    }
    BuiltXmls xmls;
    xmls.system_xml = StringFromDict(ret.get(), "system");
    xmls.integrator_xml = StringFromDict(ret.get(), "integrator");
    xmls.state_xml = StringFromDict(ret.get(), "state");
    return xmls;
}
