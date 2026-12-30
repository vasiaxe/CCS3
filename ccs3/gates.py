import hashlib

from .utils import DATA, MANIFESTS, load_config, load_json

EXPERIMENTS = ("text_only", "matched", "trained_on_Adv", "trained_on_Ele", "gathering")


def local_json(path):
    return load_json(DATA / path) if (DATA / path).exists() else None


def local_sizes(folder):
    return {file.name: file.stat().st_size for file in (DATA / folder).glob("*") if file.is_file()}


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:16]


def feature_files(model):
    names = set()
    for row in load_json(MANIFESTS / "unrelated_questions.json")["assignments"]:
        if row["model"] == model:
            for level in ("Adv", "Ele"):
                text = f"{row['question_id'].rsplit('_q', 1)[0]}_{level}"
                names |= {f"{text}.npy", f"{text}__{row['question_id']}.npy", f"{text}__{row['unrelated_id']}.npy"}
    return names


def finetuning_problems(model):
    metrics, training = local_json(f"stage1/{model}/metrics.json"), load_config()["race_training"]
    if metrics is None:
        return ["not trained"]
    if metrics.get("status") != "completed" or metrics.get("step") != metrics.get("total_steps") or "test_accuracy" not in metrics:
        return ["training not finished"]
    found = []
    if local_sizes(f"stage1/{model}/best").get("model.safetensors", 0) != metrics.get("checkpoint_bytes"):
        found.append("wrong checkpoint")
    if metrics["best_accuracy"] < training["review_below"] and model not in training["accuracy_reviewed"]:
        found.append("accuracy too low")
    return found


def feature_problems(model):
    summary, metrics = local_json(f"features/{model}/summary.json"), local_json(f"stage1/{model}/metrics.json") or {}
    if summary is None:
        return ["no features"]
    found, expected, present = [], feature_files(model), local_sizes(f"features/{model}")
    missing = expected - present.keys()
    if summary.get("status") != "completed" or missing:
        found.append("missing features")
    elif sum(present[name] for name in expected) != summary.get("bytes"):
        found.append("damaged features")
    if summary.get("checkpoint") is None or summary["checkpoint"] != metrics.get("checkpoint"):
        found.append("old features")
    return found


def head_problems(model):
    settings, metrics, present = load_config()["gaze"], local_json(f"stage1/{model}/metrics.json") or {}, local_sizes(f"gaze/{model}")
    found = {}
    for experiment in EXPERIMENTS:
        for fold in load_json(MANIFESTS / "onestop_folds.json"):
            name = f"{experiment}_batch{fold['test_batch']}"
            info = local_json(f"gaze/{model}/{name}.json") if f"{name}.json" in present else None
            if info is None or f"{name}.pt" not in present:
                found[name] = "missing"
            elif present[f"{name}.pt"] != info.get("bytes"):
                found[name] = "damaged"
            elif info.get("checkpoint") is None or info["checkpoint"] != metrics.get("checkpoint") or info.get("settings") != settings:
                found[name] = "outdated"
    return found


def problems(job, model):
    found = finetuning_problems(model)
    if job in ("gaze", "evaluation"):
        found += feature_problems(model)
    if job == "evaluation":
        found += [f"{name} {problem}" for name, problem in head_problems(model).items()]
    return found


def require(job, model):
    found = problems(job, model)
    if found:
        raise RuntimeError(f"{model}: " + ", ".join(found))
