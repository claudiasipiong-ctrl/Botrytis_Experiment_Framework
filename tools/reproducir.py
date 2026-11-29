"""Repite el TEST sellado o la medición Botrytest con los checkpoints originales."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from recursos import EVIDENCE, ROOT, file_sha

sys.path.insert(0, str(ROOT / "src"))


def original_evaluation(device, work):
    from hybrid_suite.evaluation import Evaluation
    from utils.config_loader import load_config
    from utils.hashing import sha256_file
    from utils.prepared import load_prepared_data
    from utils.reproducibility import set_global_seed

    archived = json.loads((EVIDENCE / "hybrid_method.json").read_text(encoding="utf-8"))
    weights = json.loads((EVIDENCE / "checkpoints.json").read_text(encoding="utf-8"))
    cfg = load_config()
    cfg.update(archived["method"])
    cfg["compute"]["device"] = device
    cfg["dataset"]["enforce_expected_count"] = True
    data = load_prepared_data(cfg, with_folds=True)
    if (data.dataset_hash, data.split_hash) != (weights["yolo26l"]["dataset_hash"], weights["yolo26l"]["split_hash"]):
        raise RuntimeError("El dataset o el split difieren de la evidencia sellada")
    image_ids = sorted(data.manifest.loc[data.manifest["outer_split"] == "test", "image_id"])
    if image_ids != archived["test_ids"]:
        raise RuntimeError("Los miembros de TEST difieren del freeze original")

    checkpoints = {}
    for slug, row in weights.items():
        if row["architecture"] not in archived["checkpoints"]:
            continue
        path = ROOT / "weights/final" / f"{slug}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != archived["checkpoints"][row["architecture"]]:
            raise ValueError("Checkpoint original incompatible: " + slug)
        checkpoints[row["architecture"]] = path
    if set(checkpoints) != set(archived["checkpoints"]):
        raise RuntimeError("Falta un checkpoint del freeze")
    set_global_seed(42, deterministic=True)
    return Evaluation(cfg, data, work, checkpoints.__getitem__, SimpleNamespace(check=lambda: None)), archived


def positive_counts(summary):
    p, n, bg = summary["pipeline_confusion_matrix"]
    tp, fp, fn = p[0], n[0] + bg[0], p[1] + p[2]
    def rate(num, denom):
        return num / denom if denom else 0.0

    return {"TP": tp, "FP": fp, "FN": fn, "precision": rate(tp, tp + fp),
            "recall": rate(tp, tp + fn), "F2": rate(5 * tp, 5 * tp + 4 * fn + fp)}


def audit_counts():
    archive = json.loads((EVIDENCE / "resultados_test.json").read_text(encoding="utf-8"))
    for h, summary in archive.items():
        counts = positive_counts({"pipeline_confusion_matrix": summary["matrix"]})
        if any(counts[k] != summary[k] for k in ("TP", "FP", "FN")):
            raise ValueError(f"{h}: matriz incompatible con los conteos archivados")
        print(f"{h}  TP={counts['TP']}  FP={counts['FP']}  FN={counts['FN']}  "
              f"recall={counts['recall']:.2%}  F2={counts['F2']:.2%}")


def run(args):
    from hybrid_suite.state import completed, seal
    from utils.durable import FileLock, atomic_json
    from utils.hashing import compute_code_hash, sha256_json

    work = args.salida.resolve()
    work.mkdir(parents=True, exist_ok=True)
    evaluation, archived = original_evaluation(args.device, work)
    manifest = {"method": file_sha(EVIDENCE / "hybrid_method.json"), "code": compute_code_hash(ROOT),
                "dataset": evaluation.data.dataset_hash, "split": evaluation.data.split_hash, "device": args.device}
    key = sha256_json(manifest)
    release = work / "repeticion.json"
    with FileLock(work / "reproduccion.lock"):
        if release.exists() and json.loads(release.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Salida de otra configuración. Elija un directorio de salida nuevo.")
        atomic_json(release, manifest)
        for h, point in archived["thresholds"].items():
            atomic_json(evaluation.output("point-" + h) / "point.json", point)
        if args.action == "test":
            exported = []
            for h in archived["thresholds"]:
                task = evaluation.output("test-" + h)
                task.mkdir(parents=True, exist_ok=True)
                task_key = sha256_json([key, "test", h])
                if not completed(task, task_key):
                    files = evaluation.integrated(h, "test", archived["thresholds"][h], task_key, task)
                    seal(task, task_key, files)
                summary = json.loads((task / "summary.json").read_text(encoding="utf-8"))
                reported = json.loads((EVIDENCE / "resultados_test.json").read_text(encoding="utf-8"))[h]
                calculated = positive_counts(summary)
                coincides = all(calculated[k] == reported[k] for k in ("TP", "FP", "FN"))
                exported.append({"sistema": h, **calculated, "conteos_originales": coincides})
            with (work / "comparacion_test.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(exported[0]))
                writer.writeheader()
                writer.writerows(exported)
            print(work / "comparacion_test.csv")
            if not all(row["conteos_originales"] for row in exported):
                raise RuntimeError("Una repetición difiere de los conteos de la ejecución original. Consulte el CSV.")
            return
        from hybrid_suite import mobile, video
        inputs = work / "video-inputs"
        video.make_clips(evaluation, inputs, sha256_json([key, "clips"]))
        if args.action == "botrytest":
            task = evaluation.output("mobile")
            task_key = sha256_json([key, "mobile"])
            if not completed(task, task_key):
                files = mobile.serve(evaluation, task, task_key, inputs, host=args.host, port=args.port)
                seal(task, task_key, files)
        else:
            for h in archived["thresholds"]:
                task = evaluation.output("video-" + h)
                task.mkdir(parents=True, exist_ok=True)
                task_key = sha256_json([key, "video", h])
                if not completed(task, task_key):
                    files = video.video_trial(evaluation, h, task, task_key, inputs)
                    seal(task, task_key, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("auditar", "test", "botrytest", "video"))
    parser.add_argument("--autorizar-test", action="store_true", help="Registra el acceso explícito a la partición congelada")
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    parser.add_argument("--salida", default=ROOT / "results/repeticion", type=Path)
    parser.add_argument("--host", default="127.0.0.1", choices=("127.0.0.1", "0.0.0.0"))
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    if args.action == "auditar":
        audit_counts()
        return
    if not args.autorizar_test:
        parser.error("La repetición usa el TEST original. Añada --autorizar-test de forma explícita.")
    run(args)


if __name__ == "__main__":
    main()
