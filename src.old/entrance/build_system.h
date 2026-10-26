#pragma once
// 从结构文件 + inp 选项生成 OpenMM 的 system / integrator / state
// (以 XML 字符串返回, 由调用方反序列化为对象), 逻辑与
// frag-method-on-OpenMM/script/prepare.py 保持一致.
// 支持两条结构路径:
//   - PDB + 力场文件列表 (inp 的 ff 键)
//   - Amber parm7 + rst7
// OpenMM 的 C++ API 不含 app 层 (ForceField/PDBFile/AmberPrmtopFile 均仅有
// Python 实现), 因此这里内嵌 Python 解释器执行等价的驱动脚本.
// Python home 默认从 libOpenMM.so 所在位置推导 (conda 环境的 lib/ 上一级),
// 推导失败时依次尝试 CONDA_PREFIX 环境变量和 BuildSetup::pyhome 显式指定.

#include <cstdlib>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "inp.h"
#include "util.h"

#include <Python.h>

// 生成所需的设置: 运行平台, Python home, 以及 inp 中的模拟选项/力场列表.
struct BuildSetup {
    std::string platform_name = "Reference";
    std::string pyhome; // 显式指定的 Python home, 为空则自动推导
    std::map<std::string, std::string> options; // pbc/boxsize/nonbonded/...
    std::vector<std::string> force_fields;
};

// 从解析后的 inp 选项生成 BuildSetup, 缺键时抛出异常.
inline auto BuildSetupFromInp(const InpOptions &inp) -> BuildSetup {
    BuildSetup setup;
    setup.force_fields = inp.Get("ff");

    setup.options["pbc"] = inp.GetOne("pdc", inp.GetOne("pbc", "0"));
    setup.options["boxsize"] = inp.GetOne("boxsize", "8.0");
    setup.options["nonbonded"] = inp.GetOne("nonbonded", "nocutoff");
    const std::string nonbonded = ToLower(setup.options["nonbonded"]);
    if (nonbonded == "nocutoff") {
        setup.options["cutoff"] = inp.GetOne("cutoff", "0");
    } else if (inp.Has("cutoff")) {
        setup.options["cutoff"] = inp.GetOne("cutoff");
    } else {
        throw std::runtime_error("ERROR: cutoff is required when nonbonded = " +
                                 setup.options["nonbonded"]);
    }
    setup.options["shakeH"] = inp.GetOne("shakeH", "0");
    setup.options["pressure"] = inp.GetOne("pressure", "0");

    const char *required_keys[] = {"dt", "temperature", "friction"};
    for (const char *key : required_keys) {
        if (!inp.Has(key)) {
            throw std::runtime_error(
                std::string("ERROR: missing key in inp file: ") + key);
        }
        setup.options[key] = inp.GetOne(key);
    }
    return setup;
}

// 生成的三个 XML 字符串, 由调用方反序列化为 OpenMM 对象.
struct BuiltXmls {
    std::string system_xml;
    std::string integrator_xml;
    std::string state_xml;
};

struct PyObjectDeleter {
    void operator()(PyObject *p) const { Py_XDECREF(p); }
};
using PyObj = std::unique_ptr<PyObject, PyObjectDeleter>;

// 与 prepare.py 等价的驱动脚本, 各入口由 C++ 侧按结构文件类型选择.
inline const char kDriverSource[] = R"PY(
def _parse_nonbonded(CONFIG):
    from openmm.app import (CutoffNonPeriodic, CutoffPeriodic, Ewald,
                            HBonds, LJPME, NoCutoff, PME)
    methods = {
        "nocutoff": NoCutoff,
        "cutoffnonperiodic": CutoffNonPeriodic,
        "cutoffperiodic": CutoffPeriodic,
        "ewald": Ewald,
        "pme": PME,
        "ljpme": LJPME,
    }
    nonbonded_name = CONFIG["nonbonded"].lower()
    if nonbonded_name not in methods:
        raise ValueError("Unknown nonbonded method: " + CONFIG["nonbonded"])
    if nonbonded_name in ("cutoffperiodic", "ewald", "pme", "ljpme") \
            and not int(CONFIG["pbc"]):
        raise ValueError(nonbonded_name + " requires pbc = 1")
    restraint = HBonds if int(CONFIG["shakeH"]) else None
    kwargs = {"nonbondedMethod": methods[nonbonded_name],
              "constraints": restraint}
    if nonbonded_name != "nocutoff":
        kwargs["nonbondedCutoff"] = float(CONFIG["cutoff"])
    return kwargs

def _finish(system, CONFIG, positions):
    from openmm import (MonteCarloBarostat, XmlSerializer,
                        LangevinIntegrator, Platform, Context)
    pressure = float(CONFIG["pressure"])
    temperature = float(CONFIG["temperature"])
    if pressure:
        system.addForce(MonteCarloBarostat(pressure, temperature))
    system_xml = XmlSerializer.serialize(system)

    integrator = LangevinIntegrator(temperature,
                                    float(CONFIG["friction"]),
                                    float(CONFIG["dt"]))
    integrator_xml = XmlSerializer.serialize(integrator)

    platform = Platform.getPlatformByName(CONFIG["platform"])
    context = Context(system, integrator, platform)
    context.setPositions(positions)
    state = context.getState(getPositions=True, getVelocities=True,
                             getForces=True)
    state_xml = XmlSerializer.serialize(state)
    return {"system": system_xml,
            "integrator": integrator_xml,
            "state": state_xml}

def build_pdb_main(CONFIG):
    import os
    from openmm.vec3 import Vec3
    from openmm.app import PDBFile, PDBxFile, ForceField

    pdb_path = CONFIG["pdb"]
    _, ext = os.path.splitext(pdb_path)
    if ext.lower() == ".pdb":
        pdb = PDBFile(pdb_path)
    else:
        pdb = PDBxFile(pdb_path)
    forcefield = ForceField(*CONFIG["ff"])

    if int(CONFIG["pbc"]) and pdb.topology.getPeriodicBoxVectors() is None:
        box_size = float(CONFIG["boxsize"])
        print(f"No cell info in structure file, use inp setup: {box_size} nm")
        pdb.topology.setPeriodicBoxVectors(
            [Vec3(box_size, 0, 0),
             Vec3(0, box_size, 0),
             Vec3(0, 0, box_size)])
    system = forcefield.createSystem(pdb.topology,
                                     **_parse_nonbonded(CONFIG))
    return _finish(system, CONFIG, pdb.positions)

def build_amber_main(CONFIG):
    from openmm.app import AmberPrmtopFile, AmberInpcrdFile

    prmtop = AmberPrmtopFile(CONFIG["parm7"])
    inpcrd = AmberInpcrdFile(CONFIG["rst7"])
    if inpcrd.boxVectors is not None:
        prmtop.topology.setPeriodicBoxVectors(inpcrd.boxVectors)
    system = prmtop.createSystem(**_parse_nonbonded(CONFIG))
    return _finish(system, CONFIG, inpcrd.positions)
)PY";

inline auto FindPythonHome(const std::string &override_home) -> std::string {
    if (!override_home.empty()) { return override_home; }
    // libOpenMM.so 位于 conda 环境的 lib/ 下, 其上一级即环境前缀.
    // 主程序里的 &Platform::getNumPlatforms 是 PLT 桩, dladdr 会落到可执行文件
    // 自身; 先 dlsym 拿到已加载库里的真实地址.
    void *sym = dlsym(RTLD_DEFAULT, "OpenMM_Platform_getNumPlatforms");
    if (sym == nullptr) {
        sym = dlsym(RTLD_DEFAULT, "_ZN6OpenMM8Platform15getNumPlatformsEv");
    }
    Dl_info info;
    if (sym != nullptr && dladdr(sym, &info) != 0 &&
        info.dli_fname != nullptr) {
        const std::string lib_dir = path_util::DirName(info.dli_fname);
        if (path_util::BaseName(lib_dir) == "lib") {
            return path_util::DirName(lib_dir);
        }
    }
    const char *conda = std::getenv("CONDA_PREFIX");
    if (conda != nullptr) { return conda; }
    throw std::runtime_error(
        "ERROR: cannot locate Python home, please set CONDA_PREFIX");
}

// 内嵌解释器的生命周期管理: 构造时初始化, 析构时 Finalize.
// 注意: CPython finalize 后不可在同一进程再次初始化, 因此每个进程
// 只允许构造一次本类.
class EmbeddedPython {
  public:
    // extra_source: 附加的驱动脚本 (如 TinkerFiles 入口), 在 kDriverSource
    // 之后执行, 函数同样进入 __main__ 命名空间供 Call 调用.
    explicit EmbeddedPython(const std::string &home,
                            const char *extra_source = nullptr) {
        PyConfig config;
        PyConfig_InitPythonConfig(&config);
        const std::wstring wide_home(home.begin(), home.end());
        PyStatus status =
            PyConfig_SetString(&config, &config.home, wide_home.c_str());
        if (PyStatus_IsError(status)) {
            PyConfig_Clear(&config);
            throw std::runtime_error(std::string("ERROR: python config: ") +
                                     status.err_msg);
        }
        status = Py_InitializeFromConfig(&config);
        PyConfig_Clear(&config);
        if (PyStatus_IsError(status)) {
            throw std::runtime_error(std::string("ERROR: python init: ") +
                                     status.err_msg);
        }
        initialized_ = true;

        main_module_.reset(PyImport_ImportModule("__main__"));
        if (!main_module_) {
            PyErr_Print();
            throw std::runtime_error("ERROR: failed to import __main__");
        }
        main_dict_ = PyModule_GetDict(main_module_.get());

        const PyObj exec_result(
            PyRun_String(kDriverSource, Py_file_input, main_dict_, main_dict_));
        if (!exec_result) {
            PyErr_Print();
            throw std::runtime_error("ERROR: failed to load embedded driver");
        }
        if (extra_source != nullptr) {
            const PyObj extra_result(PyRun_String(extra_source, Py_file_input,
                                                  main_dict_, main_dict_));
            if (!extra_result) {
                PyErr_Print();
                throw std::runtime_error(
                    "ERROR: failed to load extra embedded driver");
            }
        }
    }

    ~EmbeddedPython() {
        if (initialized_) {
            // 成员里持有 Python 对象, 必须先释放再 Finalize
            main_module_.reset();
            main_dict_ = nullptr;
            Py_FinalizeEx();
        }
    }

    EmbeddedPython(const EmbeddedPython &) = delete;
    auto operator=(const EmbeddedPython &) -> EmbeddedPython & = delete;

    // 调用驱动脚本中的入口函数, 返回其返回值 (新引用).
    auto Call(const char *func_name, PyObject *config) -> PyObj {
        PyObject *driver = PyDict_GetItemString(main_dict_, func_name);
        if (!driver || !PyCallable_Check(driver)) {
            throw std::runtime_error(std::string("ERROR: ") + func_name +
                                     " not defined");
        }
        PyObj ret(PyObject_CallFunctionObjArgs(driver, config, nullptr));
        if (!ret) {
            PyErr_Print();
            throw std::runtime_error(std::string("ERROR: ") + func_name +
                                     " failed");
        }
        return ret;
    }

  private:
    bool initialized_{false};
    PyObj main_module_{nullptr};
    PyObject *main_dict_{nullptr};
};

// 新建 Python 字符串对象, 失败时抛出异常.
inline auto MakePyString(const std::string &value) -> PyObj {
    PyObj str(PyUnicode_FromString(value.c_str()));
    if (!str) {
        throw std::runtime_error("ERROR: failed to create Python string");
    }
    return str;
}

// 向 dict 中写入一项字符串值, 失败时抛出异常.
inline void SetDictItem(PyObject *dict, const char *key,
                        const std::string &value) {
    const PyObj str = MakePyString(value);
    if (PyDict_SetItemString(dict, key, str.get()) != 0) {
        throw std::runtime_error(
            std::string("ERROR: failed to set config item: ") + key);
    }
}

inline auto
BuildPairsDict(const std::vector<std::pair<std::string, std::string>> &extra)
    -> PyObj {
    PyObj dict(PyDict_New());
    if (!dict) {
        throw std::runtime_error("ERROR: failed to create Python dict");
    }
    for (const auto &i : extra) {
        SetDictItem(dict.get(), i.first.c_str(), i.second);
    }
    return dict;
}

inline auto
BuildConfigDict(const BuildSetup &setup,
                const std::vector<std::pair<std::string, std::string>> &extra)
    -> PyObj {
    PyObj dict = BuildPairsDict(extra);
    SetDictItem(dict.get(), "platform", setup.platform_name);
    for (const auto &option : setup.options) {
        SetDictItem(dict.get(), option.first.c_str(), option.second);
    }

    auto ff_count = static_cast<Py_ssize_t>(setup.force_fields.size());
    const PyObj ff_list(PyList_New(ff_count));
    if (!ff_list) {
        throw std::runtime_error("ERROR: failed to create Python list");
    }
    for (Py_ssize_t i = 0; i < ff_count; ++i) {
        PyObj item = MakePyString(setup.force_fields[static_cast<size_t>(i)]);
        if (PyList_SetItem(ff_list.get(), i, item.get()) != 0) {
            throw std::runtime_error("ERROR: failed to set force field item");
        }
        [[maybe_unused]] PyObject *released =
            item.release(); // 所有权已转移给列表
    }
    if (PyDict_SetItemString(dict.get(), "ff", ff_list.get()) != 0) {
        throw std::runtime_error("ERROR: failed to set config item: ff");
    }
    return dict;
}

inline auto StringFromDict(PyObject *dict, const char *key) -> std::string {
    PyObject *value = PyDict_GetItemString(dict, key);
    if (!value || !PyUnicode_Check(value)) {
        throw std::runtime_error(std::string("ERROR: missing result: ") + key);
    }
    return PyUnicode_AsUTF8(value);
}

// 启动一次内嵌 Python 会话, 运行驱动脚本中的一个入口.
inline auto
RunDriverEntry(const BuildSetup &setup, const char *entry,
               const std::vector<std::pair<std::string, std::string>> &extra)
    -> BuiltXmls {
    EmbeddedPython python(FindPythonHome(setup.pyhome));
    const PyObj config = BuildConfigDict(setup, extra);
    const PyObj ret = python.Call(entry, config.get());
    if (!PyDict_Check(ret.get())) {
        throw std::runtime_error(std::string("ERROR: ") + entry +
                                 " returned non-dict");
    }
    BuiltXmls xmls;
    xmls.system_xml = StringFromDict(ret.get(), "system");
    xmls.integrator_xml = StringFromDict(ret.get(), "integrator");
    xmls.state_xml = StringFromDict(ret.get(), "state");
    return xmls;
}

// PDB (+inp 中的力场列表) 路径.
inline auto BuildXmlsFromPDB(const BuildSetup &setup,
                             const std::string &pdb_file) -> BuiltXmls {
    return RunDriverEntry(setup, "build_pdb_main", {{"pdb", pdb_file}});
}

// Amber parm7 + rst7 路径.
inline auto BuildXmlsFromAmber(const BuildSetup &setup,
                               const std::string &parm7_file,
                               const std::string &rst7_file) -> BuiltXmls {
    return RunDriverEntry(setup, "build_amber_main",
                          {{"parm7", parm7_file}, {"rst7", rst7_file}});
}
