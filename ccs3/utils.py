import ast
import json
import linecache
import os
import platform
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CCS3_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("CCS3_RESULTS", ROOT / "results"))
MANIFESTS = Path(os.environ.get("CCS3_MANIFESTS", ROOT / "manifests"))


def load_config(name="config.yaml"):
    with open(Path(os.environ.get("CCS3_CONFIG_DIR", ROOT)) / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run_metadata():
    import torch

    meta = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "torch", "transformers", "huggingface_hub"):
        meta[name] = str(getattr(__import__(name), "__version__", None))
    if torch.cuda.is_available():
        meta["gpu"], meta["cuda"] = torch.cuda.get_device_name(0), torch.version.cuda
    return meta


def is_definition(assignment):
    names = all(isinstance(target, ast.Name) and target.id.isupper() for target in assignment.targets)
    return names or getattr(getattr(assignment.value, "func", None), "id", None) == "load_notebook"


def notebook_definitions(path):
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    parts = []
    for number, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        tree = ast.parse(source)
        tree.body = [node for node in tree.body
                     if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))
                     or (isinstance(node, ast.Assign) and is_definition(node))]
        if tree.body:
            parts.append((number, source, tree))
    return parts


def load_notebook(name):
    path = ROOT / "notebooks" / f"{name}.ipynb"
    module_name = f"ccs3_nb_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    try:
        for number, source, tree in notebook_definitions(path):
            filename = f"{path.name}[cell {number}]"
            linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
            exec(compile(tree, filename, "exec"), module.__dict__)
    except Exception:
        del sys.modules[module_name]
        raise
    return module
