import datetime
import importlib.metadata
import platform
import re
import sys
import sysconfig
from pathlib import Path
from typing import Callable, NamedTuple

EXPECTED_DATA_FILES = [
    "ddi_pubchem_resolved_qc_with_atc.csv",
    "ddi_pubchem_resolved_qc.csv",
    "ddi_dropped_unresolved_qc.csv",
    "ddi_removed_non_drug_entities.csv",
    "drug_atc_lookup.csv",
    "drug_name_mapping_table.csv",
    "drug_name_mapping_unresolved.csv",
    "final_unique_drug_inventory_with_cid_atc.csv",
    "final_dataset_counts.csv",
]

MAIN_CSV_NAME = "ddi_pubchem_resolved_qc_with_atc.csv"
EXPECTED_MAIN_CSV_COLUMNS = 36

ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048

GRAPH_NUM_NODES = 4
GRAPH_IN_FEATURES = 8
GRAPH_OUT_FEATURES = 16

RANDOM_SEED = 0

BYTES_PER_MB = 1024 * 1024

MAX_REASON_LENGTH = 60


class CheckResult(NamedTuple):
    name: str
    passed: bool
    reason: str


def print_heading(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def shorten_reason(reason, max_length=MAX_REASON_LENGTH):
    first_line = reason.strip().splitlines()[0] if reason.strip() else ""
    if len(first_line) <= max_length:
        return first_line
    return first_line[: max_length - 3] + "..."



def is_x64_python_on_arm(machine, build_platform):
    processor_is_arm = machine.lower() in ("arm64", "aarch64")
    build_is_x64 = build_platform.lower().endswith(("amd64", "x86_64"))
    return processor_is_arm and build_is_x64


def print_system_info():
    machine = platform.machine()
    build_platform = sysconfig.get_platform()

    print_heading("System")
    print(f"Date                : {datetime.date.today().isoformat()}")
    print(f"Python version      : {platform.python_version()}")
    print(f"Python executable   : {sys.executable}")
    print(f"sys.version         : {sys.version}")
    print(f"Operating system    : {platform.platform()}")
    print(f"Processor           : {machine}  (platform.machine)")
    print(f"Python built for    : {build_platform}  (sysconfig.get_platform)")
    if is_x64_python_on_arm(machine, build_platform):
        print("Note                : this is an x64 Python running under ARM64 emulation.")


def read_requirement_names(requirements_text):
    names = []
    for line in requirements_text.splitlines():
        line = line.split("#", 1)[0].strip()  # drop the comment part
        if not line or line.startswith("-"):
            continue
        # The name stops at the first character that begins a version pin,
        # an extra or a marker: = < > ~ ! [ ; or a space.
        name = re.split(r"[=<>~!\[;\s]", line, maxsplit=1)[0]
        names.append(name)
    return names


def get_installed_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def print_package_versions():
    print_heading("Packages in requirements.txt")
    if not REQUIREMENTS_FILE.exists():
        print(f"requirements.txt not found at {REQUIREMENTS_FILE}")
        return
    package_names = read_requirement_names(REQUIREMENTS_FILE.read_text(encoding="utf-8"))
    for package_name in package_names:
        print(f"  {package_name:<18} {get_installed_version(package_name)}")



def check_data_files():
    if not RAW_DATA_DIR.is_dir():
        raise FileNotFoundError("data/raw/ folder not found (see data/README.md)")

    missing_files = []
    total_bytes = 0
    for file_name in EXPECTED_DATA_FILES:
        file_path = RAW_DATA_DIR / file_name
        if file_path.is_file():
            size_bytes = file_path.stat().st_size
            total_bytes += size_bytes
            print(f"  found    {size_bytes / BYTES_PER_MB:10.3f} MB  {file_name}")
        else:
            missing_files.append(file_name)
            print(f"  MISSING                {file_name}")

    # Anything else in the folder (ignoring hidden files such as .gitkeep).
    expected = set(EXPECTED_DATA_FILES)
    extra_files = sorted(
        path.name
        for path in RAW_DATA_DIR.iterdir()
        if path.name not in expected and not path.name.startswith(".")
    )
    for file_name in extra_files:
        print(f"  extra file, not checked: {file_name}")

    if missing_files:
        raise FileNotFoundError(
            f"{len(missing_files)} of {len(EXPECTED_DATA_FILES)} files missing "
            "(see data/README.md)"
        )
    total_mb = total_bytes / BYTES_PER_MB
    return f"all {len(EXPECTED_DATA_FILES)} files found ({total_mb:.0f} MB total)"


def check_pandas():
    import pandas as pd

    csv_path = RAW_DATA_DIR / MAIN_CSV_NAME
    if not csv_path.is_file():
        print(f"  not found: {csv_path}")
        # Kept short so the hint still fits in the summary table.
        raise FileNotFoundError("main CSV missing (see data/README.md)")

    # nrows=0 tells pandas to read the header and no data rows, so this
    header_only = pd.read_csv(csv_path, nrows=0)
    column_count = len(header_only.columns)
    print(f"  pandas {pd.__version__} read the header of {MAIN_CSV_NAME}")
    print(f"  columns found: {column_count} (expected {EXPECTED_MAIN_CSV_COLUMNS})")

    if column_count != EXPECTED_MAIN_CSV_COLUMNS:
        raise ValueError(
            f"expected {EXPECTED_MAIN_CSV_COLUMNS} columns, found {column_count}"
        )
    return f"pandas {pd.__version__}, header has {column_count} columns"


def check_rdkit():
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    molecule = Chem.MolFromSmiles(ASPIRIN_SMILES)
    # RDKit returns None (instead of raising an error) for SMILES it can't read.
    if molecule is None:
        raise ValueError("RDKit could not read the aspirin SMILES")

    # radius=2 means each bit describes an atom plus its neighbours up to
    # 2 bonds away; fpSize is the length of the bit vector.
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS
    )
    fingerprint = generator.GetFingerprint(molecule)
    bits_on = fingerprint.GetNumOnBits()
    total_bits = fingerprint.GetNumBits()
    print(f"  RDKit {rdBase.rdkitVersion}")
    print(f"  aspirin: {molecule.GetNumAtoms()} heavy atoms, {bits_on} of {total_bits} bits on")

    if total_bits != FINGERPRINT_BITS:
        raise ValueError(f"fingerprint has {total_bits} bits, expected {FINGERPRINT_BITS}")
    if bits_on == 0:
        raise ValueError("fingerprint has no bits on")
    return f"RDKit {rdBase.rdkitVersion}, aspirin has {bits_on} of {total_bits} bits on"


def check_torch():
    import torch

    torch.manual_seed(RANDOM_SEED)
    matrix_a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    matrix_b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    product = matrix_a @ matrix_b  # '@' is matrix multiplication
    # Worked by hand: [[1*5 + 2*7, 1*6 + 2*8], [3*5 + 4*7, 3*6 + 4*8]]
    expected_product = torch.tensor([[19.0, 22.0], [43.0, 50.0]])

    print(f"  torch {torch.__version__}")
    print(f"  A @ B = {product.tolist()}")
    print(f"  CUDA GPU available: {torch.cuda.is_available()}")

    if not torch.equal(product, expected_product):
        raise ValueError(f"wrong product: {product.tolist()}")
    return f"torch {torch.__version__}, 2x2 matrix multiply correct"


def check_torch_geometric():
    import torch
    import torch_geometric
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv

    torch.manual_seed(RANDOM_SEED)

    # PyG stores an undirected edge as two directed edges, one each way, so
    # edge_index has 6 columns. Row 0 is the source node, row 1 the target.
    edge_index = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3],
            [1, 0, 2, 1, 3, 2],
        ]
    )
    # Random starting features: one row per node, GRAPH_IN_FEATURES columns.
    node_features = torch.randn(GRAPH_NUM_NODES, GRAPH_IN_FEATURES)
    graph = Data(x=node_features, edge_index=edge_index)
    sage_layer = SAGEConv(GRAPH_IN_FEATURES, GRAPH_OUT_FEATURES)
    output = sage_layer(graph.x, graph.edge_index)

    print(f"  torch_geometric {torch_geometric.__version__}")
    print(
        f"  graph: {graph.num_nodes} nodes, {graph.num_edges} directed edges "
        f"(= 3 undirected), undirected: {graph.is_undirected()}"
    )
    print(f"  SAGEConv output shape: {tuple(output.shape)}")

    expected_shape = (GRAPH_NUM_NODES, GRAPH_OUT_FEATURES)
    if tuple(output.shape) != expected_shape:
        raise ValueError(f"output shape {tuple(output.shape)}, expected {expected_shape}")
    return f"torch_geometric {torch_geometric.__version__}, SAGEConv output {tuple(output.shape)}"


def check_pytest():
    import pytest

    print(f"  pytest {pytest.__version__}")
    return f"pytest {pytest.__version__} imports"


def run_check(check_name, check_function):
    print_heading(f"Check: {check_name}")
    try:
        reason = check_function()
        passed = True
    except ImportError as error:
        reason = f"import failed: {error}"
        passed = False
    except Exception as error:  # any other problem: report it, don't crash
        reason = f"{type(error).__name__}: {error}"
        passed = False

    print(f"  -> {'PASS' if passed else 'FAIL'}: {reason}")
    return CheckResult(check_name, passed, reason)


def print_summary(results):
    print_heading("Summary")
    print(f"{'Check':<20}  {'Result':<6}  Reason")
    print(f"{'-' * 20}  {'-' * 6}  {'-' * MAX_REASON_LENGTH}")
    for result in results:
        result_word = "PASS" if result.passed else "FAIL"
        print(f"{result.name:<20}  {result_word:<6}  {shorten_reason(result.reason)}")

    passed_count = sum(1 for result in results if result.passed)
    print()
    print(f"{passed_count} of {len(results)} checks passed.")


def main():
    checks: list[tuple[str, Callable[[], str]]] = [
        ("Data files", check_data_files),
        ("pandas", check_pandas),
        ("RDKit", check_rdkit),
        ("PyTorch", check_torch),
        ("PyTorch Geometric", check_torch_geometric),
        ("pytest", check_pytest),
    ]

    print("DDI-GNN environment check")
    print_system_info()
    print_package_versions()
    results = [run_check(name, function) for name, function in checks]
    print_summary(results)

    all_passed = all(result.passed for result in results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
