"""Materialización y publicación exacta de una entrega de Botrytis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

REPO = "https://github.com/claudiasipiong-ctrl/Botrytis_Experiment_Framework.git"
EXPECTED_MAIN = "75ba51d8c22eab7a3231c383957a921cd026b00c"
BRANCH = "refs/heads/main"
PREFIX = "Botrytis_Experiment_Framework/"
LIMIT = 100 * 1024 * 1024
EXCLUDED = {".git", ".github", ".env", ".venv", "__pycache__", ".pytest_cache", "evidence-local"}
BINARY = {".pt", ".pth", ".pkl", ".pickle", ".zip", ".onnx", ".pem", ".key", ".sqlite", ".db", ".mp4", ".avi"}
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|ghp_[A-Za-z0-9]{36}|"
    rb"github_pat_[A-Za-z0-9_]{55,}|AIza[A-Za-z0-9_-]{35}|AKIA[A-Z0-9]{16}"
)
REQUIRED = {
    "README.md", "requirements.txt", "tools/recursos.py", "tools/reproducir.py",
    "evidence/split_manifest.csv", "evidence/checkpoints.json",
    "src/04_build_detection_dataset.py", "src/hybrid_suite/ui/index.html",
    "protocols/noviembre/tools/entrenar.py",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()


def load_package(path):
    with ZipFile(path) as z:
        records = {}
        casefold = set()
        for entry in z.infolist():
            name = entry.filename.removeprefix(PREFIX)
            parts = PurePosixPath(name).parts
            if (not entry.filename.startswith(PREFIX) or not parts or name != "/".join(parts)
                    or not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or ".." in parts
                    or any(part.casefold() in EXCLUDED or part.lower().startswith(".env") for part in parts)
                    or (entry.external_attr >> 28) == 10 or entry.is_dir()
                    or Path(name).suffix.lower() in BINARY or entry.file_size > LIMIT
                    or name.casefold() in casefold):
                raise ValueError("Ruta o recurso rechazado: " + entry.filename)
            data = z.read(entry)
            if SECRET.search(data):
                raise ValueError("Patrón de credencial en " + name)
            records[name] = data
            casefold.add(name.casefold())
    if missing := (REQUIRED | {"PUBLICATION_MANIFEST.json"}) - records.keys():
        raise ValueError("Archivos ausentes: " + ", ".join(sorted(missing)))
    manifest = json.loads(records["PUBLICATION_MANIFEST.json"])
    actual = {name: digest(data) for name, data in records.items() if name != "PUBLICATION_MANIFEST.json"}
    if actual != manifest["sha256"]:
        raise ValueError("Contenido diferente al manifiesto SHA-256 de entrega")
    return records


def materialize(records, target):
    target.mkdir()
    for name, data in records.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def preflight(records, tree, temp):
    for name in records:
        if name.endswith(".py"):
            py_compile.compile(str(tree / name), cfile=str(temp / "build.pyc"), doraise=True)
        elif name.endswith(".json"):
            json.loads(records[name])
    if shutil.which("git") is None:
        raise FileNotFoundError("Instale Git para Windows y abra una nueva ventana de CMD.")
    if subprocess.run(["git", "--version"], check=False).returncode:
        raise RuntimeError("Git no puede ejecutarse.")


def git(repo, *args, input=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("GIT_") or k in {"GIT_ASKPASS", "GIT_TERMINAL_PROMPT"}}
    return subprocess.run(["git", "--git-dir", str(repo), "-c", "push.followTags=false",
                           "-c", "core.hooksPath=" + str(repo / "empty-hooks"), *map(str, args)],
                          input=input, stdout=subprocess.PIPE, env=env, check=True).stdout


def remote_tip(repo):
    row = git(repo, "ls-remote", "--exit-code", "origin", BRANCH).decode("ascii").split()
    if len(row) != 2 or row[1] != BRANCH or not re.fullmatch(r"[a-f0-9]{40}", row[0]):
        raise RuntimeError("Estado remoto inesperado")
    return row[0]


def verify_tree(repo, commit, records):
    expected = {k: git_id(v) for k, v in records.items()}
    found = {}
    for item in git(repo, "ls-tree", "-r", "-z", commit).decode("ascii").strip("\0").split("\0"):
        header, path = item.split("\t", 1)
        mode, kind, oid = header.split()
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise RuntimeError("Entrada Git inesperada: " + path)
        found[path] = oid
    if found != expected:
        raise RuntimeError("El árbol Git difiere de la entrega")
    return git(repo, "rev-parse", commit + "^{tree}").decode().strip()


def backup(repo, bundle, empty, tip):
    git(repo, "update-ref", BRANCH, tip)
    git(repo, "bundle", "create", bundle, BRANCH)
    git(empty, "init", "--bare", "--initial-branch=main", "--object-format=sha1", "--template=")
    git(empty, "bundle", "verify", bundle)
    git(empty, "fetch", "--no-tags", bundle, BRANCH + ":" + BRANCH)
    git(empty, "fsck", "--full", "--no-dangling")
    if git(empty, "rev-parse", BRANCH).decode().strip() != tip:
        raise RuntimeError("El respaldo recuperado difiere de main")


def publish(records, destination, *, remote=REPO, expected=EXPECTED_MAIN, simulate=False):
    durable = Path(tempfile.mkdtemp(dir=destination, prefix="Botrytis_respaldo_"))
    with tempfile.TemporaryDirectory(prefix="botrytis-publicacion-") as d:
        workspace = Path(d)
        clean = workspace / "contenido"
        materialize(records, clean)
        preflight(records, clean, workspace)
        publish_git = workspace / "publicacion.git"
        recovery = workspace / "recuperacion.git"
        git(publish_git, "init", "--bare", "--initial-branch=main", "--object-format=sha1", "--template=")
        git(publish_git, "remote", "add", "origin", remote)
        for opts in ((), ("--push",)):
            if git(publish_git, "remote", "get-url", *opts, "origin").decode().strip() != remote:
                raise RuntimeError("La configuración Git redirige el repositorio")
        if remote_tip(publish_git) != expected:
            raise RuntimeError("main cambió desde la revisión. Publicación detenida.")
        git(publish_git, "fetch", "--no-tags", "origin", BRANCH + ":refs/botrytis/anterior")
        if git(publish_git, "rev-parse", "refs/botrytis/anterior").decode().strip() != expected:
            raise RuntimeError("main cambió durante la descarga")
        bundle = durable / "main-anterior.bundle"
        backup(publish_git, bundle, recovery, expected)
        print(f"Respaldo recuperable verificado: {bundle}", flush=True)
        index = []
        for name, data in sorted(records.items()):
            oid = git(publish_git, "hash-object", "-w", "--no-filters", "--stdin", input=data).decode().strip()
            mode = "100755" if name.endswith(".sh") else "100644"
            index.append(f"{mode} {oid}\t{name}\0")
        git(publish_git, "update-index", "-z", "--index-info", input="".join(index).encode("ascii"))
        tree = git(publish_git, "write-tree").decode().strip()
        # Retain previous main as parent while replacing its complete tree.
        commit = git(publish_git, "commit-tree", tree, "-p", expected, "-m",
                     "Publica el código de investigación y la guía de reproducibilidad").decode().strip()
        if verify_tree(publish_git, commit, records) != tree or remote_tip(publish_git) != expected:
            raise RuntimeError("El árbol local o el remoto esperado cambió")
        options = ("push", "--porcelain", f"--force-with-lease={BRANCH}:{expected}", "origin", f"{commit}:{BRANCH}")
        if not simulate:
            print(git(publish_git, *options).decode(errors="replace"))
            if remote_tip(publish_git) != commit:
                raise RuntimeError("main cambió antes de la verificación posterior al push")
            git(recovery, "fetch", "--no-tags", remote, BRANCH + ":refs/botrytis/publicado")
            published = git(recovery, "rev-parse", "refs/botrytis/publicado").decode().strip()
            if published != commit or verify_tree(recovery, published, records) != tree:
                raise RuntimeError("El contenido publicado difiere del paquete")
        else:
            git(publish_git, *options[:1], "--dry-run", *options[1:])
        receipt = {"previous_main": expected, "commit": commit, "tree": tree,
                   "archive_files": len(records), "dry_run": simulate}
        (durable / "publicacion.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("publicar", "verificar", "extraer", "dataset", "pesos"))
    p.add_argument("zip", type=Path)
    p.add_argument("source", type=Path, nargs="?")
    a = p.parse_args()
    package = a.zip.resolve()
    records = load_package(package)
    if a.mode == "extraer":
        path = package.parent / PREFIX.rstrip("/")
        materialize(records, path)
        print(path)
    elif a.mode in {"dataset", "pesos"}:
        if not a.source or not a.source.is_dir():
            raise FileNotFoundError(str(a.source))
        with tempfile.TemporaryDirectory(prefix="botrytis-recursos-codigo-") as d:
            staging = Path(d) / "contenido"
            materialize(records, staging)
            subprocess.run([sys.executable, str(staging / "tools/recursos.py"), a.mode,
                            str(a.source), "--salida", str(package.parent)], check=True)
    else:
        publish(records, package.parent, simulate=a.mode == "verificar")


if __name__ == "__main__":
    main()
