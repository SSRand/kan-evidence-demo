from __future__ import annotations

import ast
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-kan-demo")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
PYKAN = WORKSPACE / "pykan"
ARTIFACT_ROOT = ROOT / "content" / "artifacts" / "kan"

sys.path.insert(0, str(PYKAN))

import matplotlib.pyplot as plt
import numpy as np
import torch
from kan import KAN, create_dataset
from kan.utils import ex_round

QUIET_LOG_EVERY = 100000
DEFAULT_EXPRESSION = "exp(0.55*sin(pi*x) + 0.35*cos(2*pi*y) + 0.45*x*y) + 0.25*sin(3*x*y)"
SAFE_FUNCTIONS = {
    "sin": torch.sin,
    "cos": torch.cos,
    "tan": torch.tan,
    "tanh": torch.tanh,
    "exp": torch.exp,
    "log": torch.log,
    "sqrt": torch.sqrt,
    "abs": torch.abs,
}
SAFE_NAMES = set(SAFE_FUNCTIONS) | {"x", "y", "pi", "e"}
SAFE_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


EXAMPLES = [
    {
        "id": "composite-wave",
        "label": "Composite wave",
        "description": "Periodic x/y structure plus an x*y interaction; good default for visible KAN edge functions.",
        "expression": DEFAULT_EXPRESSION,
    },
    {
        "id": "paper-baseline",
        "label": "Paper-style baseline",
        "description": "A smoother target close to the KAN paper's symbolic regression examples.",
        "expression": "exp(sin(pi*x) + y**2)",
    },
    {
        "id": "ripple-interaction",
        "label": "Ripple interaction",
        "description": "Radial and cross-axis oscillations that make residual changes easy to inspect.",
        "expression": "sin(pi*(x*x + y*y)) + 0.25*cos(4*pi*x)*sin(3*pi*y) + 0.2*x*y",
    },
]


def clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def validate_expression(expression: str) -> str:
    normalized = expression.strip().replace("^", "**")
    if not normalized:
        raise ValueError("Function expression is empty.")
    tree = ast.parse(normalized, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, SAFE_NODES):
            raise ValueError(f"Unsupported expression element: {node.__class__.__name__}")
        if isinstance(node, ast.Name) and node.id not in SAFE_NAMES:
            raise ValueError(f"Unsupported name: {node.id}")
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls like sin(x) are supported.")
        if isinstance(node, ast.Call) and node.func.id not in SAFE_FUNCTIONS:
            raise ValueError(f"Unsupported function: {node.func.id}")
    return normalized


def make_target(expression: str) -> Callable[[torch.Tensor], torch.Tensor]:
    normalized = validate_expression(expression)
    code = compile(ast.parse(normalized, mode="eval"), "<kan-expression>", "eval")

    def target_fn(inputs: torch.Tensor) -> torch.Tensor:
        env = {
            **SAFE_FUNCTIONS,
            "x": inputs[:, [0]],
            "y": inputs[:, [1]],
            "pi": torch.tensor(np.pi, dtype=inputs.dtype, device=inputs.device),
            "e": torch.tensor(np.e, dtype=inputs.dtype, device=inputs.device),
        }
        result = eval(code, {"__builtins__": {}}, env)
        if not torch.is_tensor(result):
            result = torch.as_tensor(result, dtype=inputs.dtype, device=inputs.device)
        if result.ndim == 0:
            result = result.expand(inputs.shape[0], 1)
        if result.ndim == 1:
            result = result[:, None]
        if result.shape != (inputs.shape[0], 1):
            raise ValueError("Expression must evaluate to one scalar value per (x, y) point.")
        if not torch.isfinite(result).all():
            raise ValueError("Expression produced non-finite values on the training grid.")
        return result

    target_fn.expression = normalized  # type: ignore[attr-defined]
    return target_fn


def to_float_grid(values: np.ndarray) -> list[list[float]]:
    return np.round(values.astype(float), 6).tolist()


def make_eval_grid(n: int = 55) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    xs = np.linspace(-1.0, 1.0, n)
    ys = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(xs, ys)
    points = torch.tensor(np.column_stack([xx.ravel(), yy.ravel()]), dtype=torch.get_default_dtype())
    return points, xs, ys


def surface_for(model: KAN, points: torch.Tensor, n: int) -> np.ndarray:
    with torch.no_grad():
        pred = model(points).detach().cpu().numpy().reshape(n, n)
    return pred


def save_model_plot(model: KAN, dataset: dict[str, torch.Tensor], folder: Path, filename: str, title: str) -> str:
    plot_dir = folder / f"_plot_{filename}"
    plot_dir.mkdir(parents=True, exist_ok=True)
    model(dataset["train_input"])
    model.plot(
        folder=str(plot_dir),
        beta=8,
        metric="forward_n",
        scale=0.72,
        in_vars=[r"$x$", r"$y$"],
        out_vars=[r"$f(x,y)$"],
        title=title,
    )
    out_file = folder / f"{filename}.png"
    plt.savefig(out_file, bbox_inches="tight", dpi=220, facecolor="white")
    plt.close("all")
    shutil.rmtree(plot_dir, ignore_errors=True)
    return str(out_file.relative_to(ROOT))


def formula_for(model: KAN) -> str:
    try:
        lib = ["x", "x^2", "x^3", "x^4", "exp", "log", "sqrt", "tanh", "sin", "cos", "abs"]
        model.auto_symbolic(lib=lib, verbose=0, r2_threshold=0.0)
        formula = model.symbolic_formula()[0][0]
        return str(ex_round(formula, 4))
    except Exception as exc:
        return f"symbolic fit unavailable: {exc.__class__.__name__}: {str(exc)[:160]}"


def capture_stage(
    *,
    stage_id: str,
    label: str,
    model: KAN,
    dataset: dict[str, torch.Tensor],
    points: torch.Tensor,
    xs: np.ndarray,
    truth: np.ndarray,
    train_loss: list[float],
    test_loss: list[float],
    formula: str,
    out_dir: Path,
) -> dict:
    n = len(xs)
    pred = surface_for(model, points, n)
    residual = pred - truth
    graph_image = save_model_plot(model, dataset, out_dir, f"graph_{stage_id}", label)
    return {
        "id": stage_id,
        "label": label,
        "width": list(model.width),
        "grid": int(model.grid),
        "trainLoss": train_loss,
        "testLoss": test_loss,
        "finalTrainLoss": float(train_loss[-1]) if train_loss else None,
        "finalTestLoss": float(test_loss[-1]) if test_loss else None,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "maxAbsResidual": float(np.max(np.abs(residual))),
        "formula": formula,
        "graphImage": graph_image,
        "predZ": to_float_grid(pred),
        "residualZ": to_float_grid(residual),
    }


def append_losses(history: dict[str, list[float]], results: dict) -> tuple[list[float], list[float]]:
    history["train"].extend(float(x) for x in results.get("train_loss", []))
    history["test"].extend(float(x) for x in results.get("test_loss", []))
    return list(history["train"]), list(history["test"])


def write_payload(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "artifacts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "artifacts.js").write_text("window.KAN_ARTIFACTS = " + json.dumps(payload) + ";\n", encoding="utf-8")


def train_artifact(
    expression: str,
    *,
    label: str,
    out_dir: Path,
    train_num: int = 900,
    test_num: int = 900,
    on_update: Callable[[dict], None] | None = None,
) -> dict:
    clean_dir(out_dir)
    target_fn = make_target(expression)
    normalized = target_fn.expression  # type: ignore[attr-defined]
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    device = torch.device("cpu")

    dataset = create_dataset(target_fn, n_var=2, train_num=train_num, test_num=test_num, seed=17, device=device)
    points, xs, ys = make_eval_grid()
    truth = target_fn(points).detach().cpu().numpy().reshape(len(xs), len(ys))
    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": {
            "paper": "arXiv:2404.19756v5",
            "algorithm": "local official pykan repository",
            "function": normalized,
            "label": label,
        },
        "x": np.round(xs, 6).tolist(),
        "y": np.round(ys, 6).tolist(),
        "truthZ": to_float_grid(truth),
        "stages": [],
        "notes": [
            "Training is intentionally performed by the local Python service; the browser only renders returned artifacts.",
            "KAN graph images are generated through official pykan model.plot().",
            "The function parser supports x, y, pi, e and sin/cos/tan/tanh/exp/log/sqrt/abs.",
        ],
    }

    def push() -> None:
        write_payload(out_dir, payload)
        if on_update:
            on_update(payload)

    history = {"train": [], "test": []}
    ckpt_path = str(out_dir / "checkpoints")
    Path(ckpt_path).mkdir(parents=True, exist_ok=True)
    (Path(ckpt_path) / "history.txt").write_text("", encoding="utf-8")

    model = KAN(width=[2, 5, 1], grid=5, k=3, seed=0, device=device, auto_save=False, ckpt_path=ckpt_path)
    result = model.fit(dataset, opt="LBFGS", steps=30, log=QUIET_LOG_EVERY)
    train_loss, test_loss = append_losses(history, result)
    payload["stages"].append(
        capture_stage(
            stage_id="coarse",
            label="5-neuron KAN",
            model=model,
            dataset=dataset,
            points=points,
            xs=xs,
            truth=truth,
            train_loss=train_loss,
            test_loss=test_loss,
            formula="numeric KAN: learnable spline activations on edges",
            out_dir=out_dir,
        )
    )
    push()

    model = model.refine(10)
    result = model.fit(dataset, opt="LBFGS", steps=30, log=QUIET_LOG_EVERY)
    train_loss, test_loss = append_losses(history, result)
    payload["stages"].append(
        capture_stage(
            stage_id="refined",
            label="Grid refinement",
            model=model,
            dataset=dataset,
            points=points,
            xs=xs,
            truth=truth,
            train_loss=train_loss,
            test_loss=test_loss,
            formula="same KAN, finer spline grid",
            out_dir=out_dir,
        )
    )
    push()

    result = model.fit(dataset, opt="LBFGS", steps=20, lamb=0.002, lamb_entropy=1.0, log=QUIET_LOG_EVERY)
    train_loss, test_loss = append_losses(history, result)
    payload["stages"].append(
        capture_stage(
            stage_id="sparse",
            label="Sparsity pressure",
            model=model,
            dataset=dataset,
            points=points,
            xs=xs,
            truth=truth,
            train_loss=train_loss,
            test_loss=test_loss,
            formula="numeric KAN after sparsity regularization",
            out_dir=out_dir,
        )
    )
    push()

    try:
        pruned = model.prune()
    except Exception:
        pruned = model
    result = pruned.fit(dataset, opt="LBFGS", steps=20, log=QUIET_LOG_EVERY)
    train_loss, test_loss = append_losses(history, result)
    symbolic_stage = capture_stage(
        stage_id="symbolic",
        label="Pruned + symbolic snap",
        model=pruned,
        dataset=dataset,
        points=points,
        xs=xs,
        truth=truth,
        train_loss=train_loss,
        test_loss=test_loss,
        formula="running pykan symbolic snap...",
        out_dir=out_dir,
    )
    payload["stages"].append(symbolic_stage)
    push()
    symbolic_stage["formula"] = formula_for(pruned)
    push()
    shutil.rmtree(ckpt_path, ignore_errors=True)
    return payload
