"""Ejecuta las etapas de la implementación experimental de noviembre."""
from __future__ import annotations

import argparse
import getpass
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "src"))
MODELS = ("yolov8n", "yolov8l", "yolo26l", "resnet50", "vit_b16", "swin_tiny", "rtdetr_r50")
STAGES = {
    "baseline": "06_run_baseline.py", "hpo": "07_run_hpo_study.py",
    "repeat": "08_repeat_top_configs.py", "aggregate": "08_repeat_top_configs.py",
    "outer_train": "09_train_outer_candidate.py", "outer_eval": "10_evaluate_outer_validation.py",
}
PREPARED = ("dataset_inventory.csv", "dataset_validation.json", "split_manifest.csv", "split_manifest.sha256",
            "split_metadata.json", "test_lock.json", "image_manifest.csv", "inner_folds_detection.csv",
            "inner_folds_detection.sha256", "inner_folds_classification.csv", "inner_folds_classification.sha256",
            "inner_folds_metadata.json")


def script(name, *args):
    subprocess.run([sys.executable, str(HERE / "src" / name), *map(str, args)], check=True, cwd=HERE)


def prepare():
    from utils.config_loader import load_config
    from utils.durable import atomic_json
    from utils.io import write_yaml
    from utils.prepared import load_prepared_data
    art = HERE / "artifacts/v4"
    art.mkdir(parents=True, exist_ok=True)
    for name in PREPARED:
        source = ROOT / "artifacts/v4" / name
        target = art / name
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise RuntimeError("Se conserva la preparación existente: " + str(target))
        if not target.exists():
            shutil.copyfile(source, target)
    cfg = load_config()
    cfg.pop("_meta", None)
    cfg["paths"].update(raw_images_dir=str(ROOT / "data/raw/images"), raw_labels_dir=str(ROOT / "data/raw/labels"))
    cfg["compute"].update(pc_id="PC-01", require_gpu=True, device="cuda:0")
    cfg["dataset"].update(n_images_expected=324, enforce_expected_count=True)
    for task in ("detector", "classifier"):
        cfg[task]["oom_fallback"] = False
    for pc in cfg["pc_registry"]["first_batch"]:
        cfg["pc_registry"]["first_batch"][pc] = list(MODELS) if pc == "PC-01" else []
    atomic_json(art / "fleet_mapping.json", {f"PC-0{i}": f"PC-0{i}" for i in (1, 2, 3)})
    config = art / "replica.yaml"
    write_yaml(config, cfg)
    load_prepared_data(load_config(config), with_folds=True)
    for name in ("04_build_detection_dataset.py", "05_build_classification_crops.py"):
        script(name, "--config", config, "--pc-id", "PC-01")
    script("00_check_environment.py", "--config", config, "--pc-id", "PC-01", "--write-reference",
           "--require-gpu", "--require-ml", "--gpu-selftest")
    print(config)


def active_path(arch):
    return HERE / "artifacts/v4/experiments/botrytis_v4" / arch / "config.yaml"


def configure_r50(cfg, allow_network, accept):
    from botrytis_r50_oficial_pinned import REV, WEIGHT_SHA, WEIGHT_SIZE, WEIGHT_URL, acquire_before_framework
    from utils.durable import atomic_json
    from utils.weights import registry
    store = HERE / "weights/rtdetr"
    if not accept:
        raise ValueError("Para registrar los pesos oficiales de RT-DETR revise sus condiciones y use --aceptar-condiciones.")
    source, weight = acquire_before_framework(store, allow_network, accept)
    catalog = registry(cfg)
    row = next(r for r in catalog["models"] if r["slug"] == "rtdetr_r50")
    row.update(filename=weight.name, compatible_pretrained=True, size_bytes=WEIGHT_SIZE,
               official_sha256=WEIGHT_SHA, source_version=REV, url=WEIGHT_URL, block_reason="")
    index = store / "catalog.json"
    atomic_json(index, catalog)
    atomic_json(weight.with_suffix(weight.suffix + ".provenance.json"),
                {"slug": "rtdetr_r50", "state": "DESCARGADO_VERIFICADO", "source_url": WEIGHT_URL,
                 "sha256": WEIGHT_SHA, "size_bytes": WEIGHT_SIZE, "license_accepted": True})
    cfg["weights"].update(registry=str(index), storage_dir=str(weight.parent), r50_source=str(source))


def run_stage(arch, job, config):
    stage = job.kind
    if arch == "rtdetr_r50" and stage not in {"baseline", "hpo"}:
        raise ValueError("El protocolo reportado de RT-DETR-R50 finaliza con HPO interno.")
    extra = []
    if stage == "repeat":
        extra = ["--config-id", job.payload["config_id"], "--seed", str(job.payload["seed"])]
    elif stage == "aggregate":
        extra = ["--aggregate-only"]
    if arch == "rtdetr_r50":
        from botrytis_r50_oficial_pinned import install_hooks
        from utils.config_loader import load_config
        install_hooks(load_config(config))
        target = HERE / "src" / STAGES[stage]
        sys.argv = [str(target), "--architecture", arch, "--config", str(config), "--pc-id", "PC-01", *extra]
        runpy.run_path(str(target), run_name="__main__")
        return
    script(STAGES[stage], "--architecture", arch, "--config", config, "--pc-id", "PC-01", *extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preparar", "ronda", "estado", "avanzar", "aprobar"))
    parser.add_argument("arch", choices=MODELS, nargs="?")
    parser.add_argument("--evidencia", help="Resultado y archivo que revisó el operador")
    parser.add_argument("--permitir-descarga", action="store_true")
    parser.add_argument("--aceptar-condiciones", action="store_true")
    a = parser.parse_args()
    if a.action == "preparar":
        prepare()
        return
    if not a.arch:
        parser.error("Indique una arquitectura.")
    from utils.architectures import get_arch
    from utils.config_loader import load_config
    from utils.experiments import create_round, verify_round
    from utils.weights import verified_local_weight
    from orchestration.study_queue import StudyQueue
    location = active_path(a.arch)
    spec = get_arch(a.arch)
    if a.action == "ronda":
        base = HERE / "artifacts/v4/replica.yaml"
        if not base.is_file():
            raise FileNotFoundError(base)
        if location.exists():
            raise FileExistsError(location)
        cfg = load_config(base)
        if a.arch == "rtdetr_r50":
            configure_r50(cfg, a.permitir_descarga, a.aceptar_condiciones)
        verified_local_weight(spec, cfg)
        config = create_round(cfg, round_id=a.arch, architecture=a.arch, operator=getpass.getuser(),
                              reason="Repetición local del protocolo de noviembre", mode="supervised")
        cfg = load_config(config)
        StudyQueue.from_cfg(cfg).plan(cfg, [spec])
        print(config)
        return

    if not location.is_file():
        raise FileNotFoundError(location)
    cfg = load_config(location)
    verify_round(cfg, architecture=a.arch)
    queue = StudyQueue.from_cfg(cfg)
    queue.bind(cfg)
    jobs = [j for j in queue.jobs() if j.kind in STAGES and (a.arch != "rtdetr_r50" or j.kind in {"baseline", "hpo"})]
    if a.action == "estado":
        for job in jobs:
            print(job.job_id, job.status)
        return
    reviews = [j for j in jobs if j.status == "PENDING_REVIEW"]
    if a.action == "aprobar":
        if len(reviews) != 1:
            parser.error("Debe existir exactamente una etapa pendiente de revisión.")
        evidence = a.evidencia or input(f"Evidencia revisada para {reviews[0].job_id}: ").strip()
        queue.approve(reviews[0].job_id, operator=getpass.getuser(), evidence=evidence)
        return
    if reviews:
        raise RuntimeError("Revise primero la etapa " + reviews[0].job_id)
    done = {j.job_id for j in jobs if j.status == "COMPLETE"}
    ready = sorted((j for j in jobs if j.status == "PENDING" and set(j.depends_on) <= done),
                   key=lambda j: (j.priority, j.job_id))
    if not ready:
        print("Etapas terminadas." if len(done) == len(jobs) else "Sin etapas listas. Revise el estado y los registros.")
        return
    run_stage(a.arch, ready[0], location)
    if ready[0].kind == "outer_eval":
        queue.finish(ready[0].job_id, "COMPLETE")


if __name__ == "__main__":
    main()
