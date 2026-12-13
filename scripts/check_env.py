"""Check that this machine can run every part of the DDI-GNN pipeline.

Run it from the repo root:

    .venv\\Scripts\\python.exe scripts\\check_env.py      (Windows)
    .venv/bin/python scripts/check_env.py                (macOS / Linux)

What it does, in order:
1. Prints the Python version, the operating system and the processor.
2. Prints the installed version of every package in requirements.txt.
3. Runs six small checks: data files, pandas, RDKit, PyTorch,
   PyTorch Geometric and pytest. Each check runs on its own, so one
   failure doesn't stop the others.
4. Prints a PASS/FAIL summary table, then exits with code 0 if every
   check passed, otherwise 1.

It never installs anything and never uses the network.
"""

import datetime
import importlib.metadata
import platform
import re
import sys
import sysconfig
from pathlib import Path
from typing import Callable, NamedTuple

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The repo root is the folder above scripts/. Building every path from it
# (instead of typing C:\Users\...) means the script works on Alex's machine too.
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
REQUIREMENTS_FILE = REPO_ROOT / "requirements.txt"

# The 9 Zenodo files listed in data/README.md.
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

# The primary input file and how many columns its header should have.
MAIN_CSV_NAME = "ddi_pubchem_resolved_qc_with_atc.csv"
EXPECTED_MAIN_CSV_COLUMNS = 36

# RDKit check: aspirin, turned into the same kind of fingerprint we plan
# to use as node features (Morgan, radius 2, 2,048 bits).
ASPIRIN_SMILES = "CC(=O)OC1=CC=CC=C1C(=O)O"
FINGERPRINT_RADIUS = 2
FINGERPRINT_BITS = 2048

# PyTorch Geometric check: a tiny 4-node graph through one SAGEConv layer.
GRAPH_NUM_NODES = 4
GRAPH_IN_FEATURES = 8
GRAPH_OUT_FEATURES = 16

# Fixed seed so the random numbers are the same on every run.
RANDOM_SEED = 0

# 1 MB here means 1024 * 1024 bytes, which matches the sizes in data/README.md.
BYTES_PER_MB = 1024 * 1024

# The summary table cuts reasons to this length; full errors are printed above it.
MAX_REASON_LENGTH = 60


class CheckResult(NamedTuple):
    """The outcome of one check: its name, whether it passed, and why."""

    name: str
    passed: bool
    reason: str


# ---------------------------------------------------------------------------
# Printing helpers
# ---------------------------------------------------------------------------


def print_heading(title):
    """Print a section title between two lines of '=' so the output is easy to scan.

    Input: title (str), the text to show.
    Output: none (prints to the screen).
    """
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def shorten_reason(reason, max_length=MAX_REASON_LENGTH):
    """Cut a reason down to one short line for the summary table.

    Inputs:
        reason (str): the full reason, possibly several lines long.
        max_length (int): the longest result allowed.
    Output: the first line of the reason, ending in "..." if it was cut.
    """
    first_line = reason.strip().splitlines()[0] if reason.strip() else ""
    if len(first_line) <= max_length:
        return first_line
    return first_line[: max_length - 3] + "..."


# ---------------------------------------------------------------------------
# Part 1: system and package versions
# ---------------------------------------------------------------------------


def is_x64_python_on_arm(machine, build_platform):
    """Tell whether an x64 Python is running on an ARM processor (emulation).

    On Kaden's laptop the processor is ARM64, but the Python in .venv was
    built for x64 (AMD64). Windows runs it through emulation. That works,
    but it's worth knowing when a package misbehaves.

    Inputs:
        machine (str): the processor, from platform.machine(), e.g. "ARM64".
        build_platform (str): what Python was built for, from
            sysconfig.get_platform(), e.g. "win-amd64" or "win-arm64".
    Output: True if the processor is ARM and the Python build is x64.
    """
    processor_is_arm = machine.lower() in ("arm64", "aarch64")
    build_is_x64 = build_platform.lower().endswith(("amd64", "x86_64"))
    return processor_is_arm and build_is_x64


def print_system_info():
    """Print the date, Python version, operating system and processor.

    Both the processor (platform.machine) and the platform Python was built
    for (sysconfig.get_platform) are printed, because on an ARM laptop they
    can differ.

    Output: none (prints to the screen).
    """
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
    """Pull the package names out of the text of a requirements.txt file.

    A line can have a comment after '#', and may later get a version pin
    such as 'pandas==2.2.3'. Both are removed. Blank lines and pip options
    (lines starting with '-') are skipped.

    Input: requirements_text (str), the whole file as one string.
    Output: a list of package names in file order, e.g. ["pandas", "numpy"].
    """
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
    """Look up the installed version of a package without importing it.

    importlib.metadata reads pip's install records, so this is fast and
    works even if the package itself is broken and can't be imported.

    Input: package_name (str), the name used in requirements.txt.
    Output: the version as a string, or "not installed".
    """
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def print_package_versions():
    """Print the installed version of every package in requirements.txt.

    Output: none (prints to the screen). If requirements.txt is missing,
    it prints a note instead of crashing.
    """
    print_heading("Packages in requirements.txt")
    if not REQUIREMENTS_FILE.exists():
        print(f"requirements.txt not found at {REQUIREMENTS_FILE}")
        return
    package_names = read_requirement_names(REQUIREMENTS_FILE.read_text(encoding="utf-8"))
    for package_name in package_names:
        print(f"  {package_name:<18} {get_installed_version(package_name)}")


# ---------------------------------------------------------------------------
# Part 2: the six checks
#
# Each check function either returns a short success message, or raises an
# error that says what went wrong. run_check() (further down) catches the
# error, so one failing check never stops the others.
#
# Packages are imported *inside* each check, not at the top of the file.
# That way a missing package only fails its own check instead of crashing
# the whole script before it starts.
# ---------------------------------------------------------------------------


def check_data_files():
    """Check that the 9 raw data files are in data/raw/, and print each size.

    Files in data/raw/ that aren't on the list (e.g. Dataset_view.py) are
    mentioned but don't cause a failure.

    Output: a short success message (str).
    Raises: FileNotFoundError if the folder or any of the 9 files is missing.
    """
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
    """Read only the header row of the main CSV with pandas and count its columns.

    Output: a short success message (str).
    Raises: FileNotFoundError if the CSV is missing; ValueError if the
    column count isn't 36.
    """
    import pandas as pd

    csv_path = RAW_DATA_DIR / MAIN_CSV_NAME
    if not csv_path.is_file():
        print(f"  not found: {csv_path}")
        # Kept short so the hint still fits in the summary table.
        raise FileNotFoundError("main CSV missing (see data/README.md)")

    # nrows=0 tells pandas to read the header and no data rows, so this
    # takes a fraction of a second even though the file is about 287 MB.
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
    """Turn aspirin's SMILES into a 2,048-bit Morgan fingerprint (radius 2).

    Output: a short success message (str) with the number of bits that are on.
    Raises: ValueError if RDKit can't read the SMILES or the fingerprint
    looks wrong.
    """
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator

    molecule = Chem.MolFromSmiles(ASPIRIN_SMILES)
    # RDKit returns None (instead of raising an error) for SMILES it can't read.
    if molecule is None:
        raise ValueError("RDKit could not read the aspirin SMILES")

    # The "generator" is RDKit's current way to make Morgan fingerprints.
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
    """Create two small tensors with PyTorch and multiply them.

    The answer is known in advance, so we can check that PyTorch got it right.

    Output: a short success message (str).
    Raises: ValueError if the product is wrong.
    """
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
    """Build a 4-node graph with 3 undirected edges and run one SAGEConv layer.

    This is the same kind of layer the GraphSAGE model will use.

    Output: a short success message (str) with the output shape.
    Raises: ValueError if the output shape isn't (4 nodes, 16 features).
    """
    import torch

    # Importing torch_geometric may print a FutureWarning about
    # torch.jit.script. That is only a warning, not an error, so it does not
    # make this check fail.
    import torch_geometric
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv

    torch.manual_seed(RANDOM_SEED)

    # The graph is a path: 0 - 1 - 2 - 3 (3 undirected edges).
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

    # One GraphSAGE layer: each node averages its neighbours' features and
    # combines them with its own, giving GRAPH_OUT_FEATURES new features.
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
    """Check that pytest imports (we use it to run the tests in tests/).

    Output: a short success message (str).
    """
    import pytest

    print(f"  pytest {pytest.__version__}")
    return f"pytest {pytest.__version__} imports"


# ---------------------------------------------------------------------------
# Part 3: running the checks and printing the summary
# ---------------------------------------------------------------------------


def run_check(check_name, check_function):
    """Run one check, catching any error so the other checks still run.

    Inputs:
        check_name (str): the name shown in the output, e.g. "RDKit".
        check_function (callable): one of the check_... functions above.
    Output: a CheckResult with the name, PASS (True) or FAIL (False), and
    a reason.
    """
    print_heading(f"Check: {check_name}")
    try:
        reason = check_function()
        passed = True
    except ImportError as error:
        # The package is missing, or installed but broken (for example a
        # compiled part that won't load on this processor).
        reason = f"import failed: {error}"
        passed = False
    except Exception as error:  # any other problem: report it, don't crash
        reason = f"{type(error).__name__}: {error}"
        passed = False

    print(f"  -> {'PASS' if passed else 'FAIL'}: {reason}")
    return CheckResult(check_name, passed, reason)


def print_summary(results):
    """Print one line per check with PASS or FAIL and a short reason.

    Input: results (list of CheckResult).
    Output: none (prints to the screen).
    """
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
    """Run the whole environment check.

    Output: the exit code (int): 0 if every check passed, otherwise 1.
    """
    # (name shown in the output, function that does the check)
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
    # sys.exit passes the code to the shell: 0 means success, 1 means failure.
    sys.exit(main())
