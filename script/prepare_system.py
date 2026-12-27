#!/usr/bin/env python3
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BuildResult:
    system: object
    positions: object = None
    velocities: object = None
    box: object = None
    time: float = 0.0
    topology: object = None


def parse_inp(path):
    lines = Path(path).read_text().splitlines()[1:]
    body = "\n".join(
        line for line in lines if line.strip() and not line.lstrip().startswith("#")
    )
    body = body.replace(",", "\n")
    body = "".join(char for char in body if char not in " \t\r")

    config = {}
    for entry in body.splitlines():
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"bad option in inp file: {entry}")
        key, value = entry.split("=", 1)
        config[key.lower()] = value.split(";")
    return config


def get_one(config, key, fallback=None):
    values = config.get(key.lower())
    if values and values[0]:
        return values[0]
    if fallback is not None:
        return fallback
    raise ValueError(f"missing key in inp file: {key}")


def get_flag(config, key, fallback="0"):
    return int(get_one(config, key, fallback)) != 0


def get_box(config):
    from openmm.vec3 import Vec3

    size = float(get_one(config, "boxsize", "8.0"))
    return Vec3(size, 0, 0), Vec3(0, size, 0), Vec3(0, 0, size)


def get_system_options(config, kind, nocutoff=False):
    """nocutoff=True 时固定为 NoCutoff、非周期，不读 inp 的 nonbonded/cutoff。

    溶质 System（--solute-system）使用此模式：周期溶质 System 会把溶质与自身周期像
    的作用一并扣除，而这部分应保留在 full System 中。
    """
    from openmm import app

    if nocutoff:
        periodic = False
        method_name = "nocutoff"
        cutoff_text = ""
    else:
        periodic = get_flag(config, "pdc", get_one(config, "pbc", "0"))
        method_name = get_one(
            config, "nonbonded", "pme" if kind == "amoeba" else "nocutoff"
        ).lower()
        cutoff_text = get_one(config, "cutoff", "")
    
    shake_h = get_flag(config, "shakeH")
    polarization = get_one(config, "polarization", "mutual").lower()
    mutual_epsilon_text = get_one(config, "mutualinducedtargetepsilon", "")
    ewald_tolerance_text = get_one(config, "ewalderrortolerance", "")
    vdw_cutoff_text = get_one(config, "vdwcutoff", "")
    
    cutoff = float(cutoff_text) if cutoff_text else None
    mutual_epsilon = float(mutual_epsilon_text) if mutual_epsilon_text else None
    ewald_tolerance = float(ewald_tolerance_text) if ewald_tolerance_text else None
    vdw_cutoff = float(vdw_cutoff_text) if vdw_cutoff_text else None
    
    methods = {
        "nocutoff": app.NoCutoff,
        "pme": app.PME,
    }
    if kind != "amoeba":
        methods.update(
            cutoffnonperiodic=app.CutoffNonPeriodic,
            cutoffperiodic=app.CutoffPeriodic,
            ewald=app.Ewald,
            ljpme=app.LJPME,
        )
        
    if method_name not in methods:
        raise ValueError(
            f"unsupported {kind} nonbonded method {method_name}; "
            f"choose {', '.join(methods)}"
        )
    if method_name in ("cutoffperiodic", "ewald", "pme", "ljpme") and not periodic:
        raise ValueError(f"nonbonded={method_name} requires pdc=1")
    if method_name != "nocutoff" and cutoff is None:
        raise ValueError("missing key in inp file: cutoff")
    if polarization not in ("mutual", "direct", "extrapolated"):
        raise ValueError("polarization must be mutual, direct, or extrapolated")

    options = {"nonbondedMethod": methods[method_name]}
    if cutoff is not None and method_name != "nocutoff":
        options["nonbondedCutoff"] = cutoff
    if kind != "amoeba":
        options["constraints"] = app.HBonds if shake_h else None
        return options, periodic

    options["polarization"] = polarization
    amoeba_values = {
        "mutualInducedTargetEpsilon": mutual_epsilon,
        "ewaldErrorTolerance": ewald_tolerance,
        "vdwCutoff": vdw_cutoff,
    }
    options.update(
        {key: value for key, value in amoeba_values.items() if value is not None}
    )
    return options, periodic


def build_openmm(files, config, options, periodic):
    from openmm import app

    if len(files) != 1:
        raise ValueError("openmm requires exactly one PDB/PDBx/mmCIF file")
    if not config.get("ff"):
        raise ValueError("openmm requires ff in the inp file")

    path = files[0]
    suffix = Path(path).suffix.lower()
    if suffix == ".pdb":
        structure = app.PDBFile(path)
    elif suffix in (".pdbx", ".cif"):
        structure = app.PDBxFile(path)
    else:
        raise ValueError("openmm input must be .pdb, .pdbx, or .cif")

    topology = structure.topology
    if periodic and topology.getPeriodicBoxVectors() is None:
        topology.setPeriodicBoxVectors(get_box(config))
    system = app.ForceField(*config["ff"]).createSystem(topology, **options)
    return BuildResult(
        system,
        structure.positions,
        box=topology.getPeriodicBoxVectors(),
        topology=topology,
    )


def parse_regions(config, num_atoms):
    """inp 的 regions 展开为 0-based 原子序号，规则与 main 的 ParseAtomRegions 一致。"""
    count = int(get_one(config, "regions", "0"))
    if count <= 0:
        raise ValueError("--solute-system requires regions in the inp file")
    selected = []
    for region in range(1, count + 1):
        values = config.get(f"region{region}", [])
        if len(values) != 2:
            raise ValueError(f"region{region} must be begin;end")
        begin, end = int(values[0]), int(values[1])
        if not 1 <= begin <= end <= num_atoms:
            raise ValueError(
                f"region{region} = {begin};{end} is outside 1..{num_atoms}"
            )
        selected.extend(range(begin - 1, end))
    if len(set(selected)) != len(selected):
        raise ValueError("regions overlap")
    return selected


def extract_topology(topology, selected):
    """按 selected 的顺序取出子拓扑：第 k 个选中原子就是溶质的第 k 个原子。"""
    from openmm import app

    atoms = list(topology.atoms())
    chosen = set(selected)
    solute = app.Topology()
    new_atoms = {}
    old_chain = old_residue = chain = residue = None
    for index in selected:
        atom = atoms[index]
        if atom.residue is not old_residue:
            old_residue = atom.residue
            if any(other.index not in chosen for other in old_residue.atoms()):
                raise ValueError(
                    f"regions cut through residue {old_residue.name} {old_residue.id}"
                )
            if old_residue.chain is not old_chain:
                old_chain = old_residue.chain
                chain = solute.addChain(old_chain.id)
            residue = solute.addResidue(
                old_residue.name, chain, old_residue.id, old_residue.insertionCode
            )
        new_atoms[index] = solute.addAtom(atom.name, atom.element, residue, atom.id)

    for bond in topology.bonds():
        inside = [atom.index in chosen for atom in bond]
        if all(inside):
            solute.addBond(
                new_atoms[bond[0].index], new_atoms[bond[1].index], bond.type, bond.order
            )
        elif any(inside):
            raise ValueError(f"regions cut the bond {bond[0]} - {bond[1]}")
    return solute


def build_openmm_solute(topology, config, options):
    from openmm import app

    solute = extract_topology(topology, parse_regions(config, topology.getNumAtoms()))
    system = app.ForceField(*config["ff"]).createSystem(solute, **options)
    return BuildResult(system, topology=solute)


def build_amber(files, config, options, periodic):
    from openmm import app

    if len(files) not in (1, 2):
        raise ValueError("amber requires prmtop and an optional rst7/inpcrd")
    structure = app.AmberPrmtopFile(files[0])
    coordinates = app.AmberInpcrdFile(files[1]) if len(files) == 2 else None

    positions = coordinates.positions if coordinates else None
    velocities = getattr(coordinates, "velocities", None) if coordinates else None
    box = coordinates.boxVectors if coordinates else None
    box = box or structure.topology.getPeriodicBoxVectors()
    if box is None and periodic:
        box = get_box(config)
    if box is not None:
        structure.topology.setPeriodicBoxVectors(box)

    system = structure.createSystem(**options)
    return BuildResult(system, positions, velocities, box, topology=structure.topology)


def build_amoeba(files, config, options, periodic):
    from openmm import app

    suffix = Path(files[0]).suffix.lower()
    if suffix in (".pdb", ".pdbx", ".cif"):
        if len(files) != 1:
            raise ValueError(
                "AMOEBA ForceField input requires exactly one PDB/PDBx/mmCIF file"
            )
        if not config.get("amoebaff"):
            raise ValueError(
                "AMOEBA ForceField input requires amoebaff in the inp file"
            )
        structure = (
            app.PDBFile(files[0]) if suffix == ".pdb" else app.PDBxFile(files[0])
        )
        topology = structure.topology
        if periodic and topology.getPeriodicBoxVectors() is None:
            topology.setPeriodicBoxVectors(get_box(config))
        system = app.ForceField(*config["amoebaff"]).createSystem(topology, **options)
        return BuildResult(
            system,
            structure.positions,
            box=topology.getPeriodicBoxVectors(),
            topology=topology,
        )

    if len(files) < 2:
        raise ValueError(
            "amoeba requires Tinker XYZ followed by PRM/KEY files, "
            "or one PDB/PDBx/mmCIF file with amoebaff"
        )
    if not hasattr(app, "TinkerFiles"):
        raise ValueError(
            "TinkerFiles requires OpenMM >= 8.4; use PDB/PDBx/mmCIF with amoebaff "
            "on older versions"
        )
    box = get_box(config) if periodic else None
    structure = app.TinkerFiles(files[0], files[1:], periodicBoxVectors=box)
    system = structure.createSystem(**options)
    return BuildResult(
        system, structure.getPositions(), box=box, topology=structure.topology
    )


def apply_coord(result, path):
    from openmm import XmlSerializer

    state = XmlSerializer.deserialize(Path(path).read_text())
    if not hasattr(state, "getPositions"):
        raise ValueError(f"--coord is not an OpenMM State XML: {path}")
    result.positions = state.getPositions()
    result.time = state.getTime()
    try:
        velocities = state.getVelocities()
        result.velocities = velocities if len(velocities) == len(result.positions) else None
    except Exception:
        result.velocities = None
    if result.system.usesPeriodicBoundaryConditions():
        try:
            result.box = state.getPeriodicBoxVectors()
        except Exception:
            pass


def make_integrator(config):
    from openmm import LangevinIntegrator

    return LangevinIntegrator(
        float(get_one(config, "temperature")),
        float(get_one(config, "friction")),
        float(get_one(config, "dt")),
    )


def serialize_state(result, platform_name):
    from openmm import Context, Platform, XmlSerializer

    if result.positions is None:
        raise ValueError("generating --state requires structure coordinates or --coord")
    if len(result.positions) != result.system.getNumParticles():
        raise ValueError("coordinate and System particle counts differ")

    context = Context(
        result.system,
        make_integrator({"temperature": "300", "friction": "1", "dt": "0.001"}),
        Platform.getPlatformByName(platform_name),
    )
    context.setPositions(result.positions)
    has_velocities = result.velocities is not None and len(result.velocities) == len(
        result.positions
    )
    if has_velocities:
        context.setVelocities(result.velocities)
    context.setTime(result.time)
    if result.box is not None and result.system.usesPeriodicBoundaryConditions():
        context.setPeriodicBoxVectors(*result.box)
    state = context.getState(getPositions=True, getVelocities=has_velocities)
    return XmlSerializer.serialize(state)


def write_residue_info(path, topology, num_particles):
    """蛋白分块用的残基信息：每个原子一行，原子序号 残基序号 残基名 原子名。

    原子顺序必须与对应的溶质 System 一致；main 据此确定残基归属与残基类型。
    """
    if topology is None:
        raise ValueError("--residue-info requires a structure with residues")
    atoms = list(topology.atoms())
    if len(atoms) != num_particles:
        raise ValueError(
            f"--residue-info: topology has {len(atoms)} atoms, "
            f"System has {num_particles}"
        )
    lines = ["# protein residue info: atom residue residue_name atom_name"]
    for index, atom in enumerate(atoms):
        lines.append(f"{index} {atom.residue.index} {atom.residue.name} {atom.name}")
    Path(path).write_text("\n".join(lines) + "\n")


def prepare(args):
    from openmm import MonteCarloBarostat, XmlSerializer

    config = parse_inp(args.input)
    options, periodic = get_system_options(config, args.command)
    builders = {
        "openmm": build_openmm,
        "amber": build_amber,
        "amoeba": build_amoeba,
    }
    result = builders[args.command](args.files, config, options, periodic)
    solute_result = None
    if args.command == "amoeba":
        # 溶质 System 固定为 NoCutoff、非周期，其余选项仍取自 inp；
        # main-nucleic-amoeba 的溶质扣除与长程项都取自它
        solute_options, solute_periodic = get_system_options(
            config, args.command, nocutoff=True
        )
        solute_result = build_amoeba(
            args.solute_amoeba, config, solute_options, solute_periodic
        )
    elif args.command == "openmm" and args.solute_system:
        solute_options, _ = get_system_options(config, args.command, nocutoff=True)
        solute_result = build_openmm_solute(result.topology, config, solute_options)
    if args.coord:
        apply_coord(result, args.coord)

    pressure = float(get_one(config, "pressure", "0"))
    if pressure:
        result.system.addForce(
            MonteCarloBarostat(pressure, float(get_one(config, "temperature")))
        )

    state_xml = serialize_state(result, args.platform) if args.state else None
    integrator_xml = (
        XmlSerializer.serialize(make_integrator(config)) if args.integrator else None
    )
    Path(args.system).write_text(XmlSerializer.serialize(result.system))
    if solute_result:
        Path(args.solute_system).write_text(
            XmlSerializer.serialize(solute_result.system)
        )
    if args.residue_info:
        # 生成了溶质 System 时按溶质输出
        info_result = solute_result or result
        write_residue_info(
            args.residue_info,
            info_result.topology,
            info_result.system.getNumParticles(),
        )
    if args.state:
        Path(args.state).write_text(state_xml)
    if args.integrator:
        Path(args.integrator).write_text(integrator_xml)


def make_parser():
    parser = argparse.ArgumentParser(
        description="Build OpenMM System/State/Integrator XML files"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {
        "openmm": "PDB/PDBx/mmCIF with ff XML from inp",
        "amber": "Amber prmtop with optional rst7/inpcrd",
        "amoeba": "Tinker XYZ with PRM/KEY, or PDB/PDBx/mmCIF with amoebaff XML",
    }
    for command, help_text in commands.items():
        subparser = subparsers.add_parser(command, help=help_text)
        subparser.add_argument("files", nargs="+", help=help_text)
        subparser.add_argument("-i", "--input", required=True, help="inp option file")
        subparser.add_argument("--system", required=True, help="output System XML")
        subparser.add_argument("--state", help="optional output State XML")
        subparser.add_argument("--integrator", help="optional output Integrator XML")
        subparser.add_argument("--coord", help="State XML overriding coordinates")
        subparser.add_argument(
            "--platform", default="Reference", help="platform used to create State"
        )
        subparser.add_argument(
            "--residue-info",
            help="output protein residue info for fragmentation "
            "(follows --solute-system when given)",
        )
    subparsers.choices["openmm"].add_argument(
        "--solute-system",
        help="optional output solute System XML, cut from the full structure by "
        "the inp regions (always NoCutoff, non-periodic)",
    )
    amoeba_parser = subparsers.choices["amoeba"]
    amoeba_parser.add_argument(
        "--solute-amoeba",
        nargs="+",
        required=True,
        metavar="FILE",
        help="solute Tinker XYZ with PRM/KEY, or PDB/PDBx/mmCIF with amoebaff XML",
    )
    amoeba_parser.add_argument(
        "--solute-system",
        required=True,
        help="output solute AMOEBA System XML (always NoCutoff, non-periodic)",
    )
    return parser


def main():
    args = make_parser().parse_args()
    try:
        prepare(args)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
