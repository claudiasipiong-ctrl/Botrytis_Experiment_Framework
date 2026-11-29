"""Empaqueta o instala los recursos originales sin alterar los respaldos."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import shutil
import struct
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
PC1 = "ConsolidadoPC1_2511"
TESIS = "TESIS_PC-01_20261106T011248Z_80fb7f"
LABELS = "PC-01/00_DATOS_COMPARTIDOS/raw_labels_dir/b16cbd2a1a/"
OBJECTS = "HybridSuite/PC-01/objects/"
DATASET = "Botrytis_Dataset_v1.zip"
WEIGHTS = "Botrytis_Checkpoints_v1.zip"
LOCK_FILES = (
    "dataset_inventory.csv", "dataset_validation.json", "split_manifest.csv",
    "split_manifest.sha256", "split_metadata.json", "test_lock.json",
    "image_manifest.csv", "inner_folds_detection.csv", "inner_folds_detection.sha256",
    "inner_folds_classification.csv", "inner_folds_classification.sha256",
    "inner_folds_metadata.json",
)
COPY_SIZE = 1024 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


def rows(name):
    with (EVIDENCE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def normalized(data):
    data = data.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return data.rstrip() + b"\n" if data.strip() else b""


def original(base, archive, member):
    plain = base / archive / member
    if plain.is_file():
        return plain
    if archive == TESIS:
        flat = base / archive / "TESIS_PC-01" / member
        if flat.is_file():
            return flat
    return None


@contextlib.contextmanager
def original_labels(base, temp):
    base_zip = base / (TESIS + ".zip")
    inner = next((p for p in (base / TESIS / "TESIS_PC-01.zip", base / "TESIS_PC-01.zip") if p.is_file()), None)
    if inner is None and not original(base, TESIS, LABELS + "b1602e5f-IMG_6569.txt"):
        if not base_zip.is_file():
            raise FileNotFoundError(base_zip)
        inner = temp / "TESIS_PC-01.zip"
        with ZipFile(base_zip) as outer, outer.open(TESIS + "/TESIS_PC-01.zip") as source, inner.open("xb") as out:
            shutil.copyfileobj(source, out, COPY_SIZE)
    with (ZipFile(inner) if inner else contextlib.nullcontext()) as zipped:
        def get(name):
            member = LABELS + name
            if path := original(base, TESIS, member):
                return path.read_bytes()
            if zipped:
                return zipped.read(member)
            raise FileNotFoundError(member)
        yield get


@contextlib.contextmanager
def pc1_reader(base):
    path = base / (PC1 + ".zip")
    with (ZipFile(path) if path.is_file() else contextlib.nullcontext()) as archive:
        @contextlib.contextmanager
        def open_original(member):
            if local := original(base, PC1, member):
                with local.open("rb") as f:
                    yield f
            elif archive:
                with archive.open(member) as f:
                    yield f
            else:
                raise FileNotFoundError(base / PC1 / member)
        yield open_original


def png_metadata(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Firma PNG incorrecta")
    start, types = 8, set()
    while start + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, start)
        start += 12 + length
        if kind in {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME", b"iCCP"}:
            types.add(kind.decode("ascii"))
        if kind == b"IEND" and start == len(data):
            return types
    raise ValueError("PNG incompleto o con bytes después de IEND")


def dataset_hash(inventory, label_hashes):
    expected = read_json("dataset_validation.json")
    manifest = "".join(f"{r['image_id']}\t{r['image_sha256']}\t{r['label_sha256']}\n"
                       for r in sorted(inventory, key=lambda record: record["image_id"]))
    labels = "".join(f"{name}\0{label_hashes[name]}\0" for name in sorted(label_hashes))
    combination = f"{sha(manifest.encode())}:{sha(labels.encode())}"
    return sha(f"{expected['semantic_fingerprint']}:{combination}:None".encode())


def write_dataset(base, output, temp):
    inventory = rows("dataset_inventory.csv")
    assignment = {r["image_id"]: r["outer_split"] for r in rows("split_manifest.csv")}
    crc = read_json("label_archival_crc.json")
    if Counter(assignment.values()) != {"train": 227, "validation": 65, "test": 32}:
        raise ValueError("Conteos inesperados en el split original")
    if len(inventory) != 324 or {r["image_id"] for r in inventory} != set(assignment):
        raise ValueError("Identidades incoherentes en el dataset original")
    for kind in ("classification", "detection"):
        name = f"inner_folds_{kind}.csv"
        fold_rows = rows(name)
        ids = {r["image_id"] for r in fold_rows}
        if len(fold_rows) != 227 or ids != {i for i, s in assignment.items() if s == "train"}:
            raise ValueError(f"Pliegues incoherentes: {kind}")
    by_hash = defaultdict(set)
    pixels = {r["image_id"]: r["pixel_sha256"] for r in rows("split_content_hashes.csv")}
    inventory_by_image = {r["image_id"]: r for r in inventory}
    for iid, split in assignment.items():
        by_hash[("file", inventory_by_image[iid]["image_sha256"])].add(split)
        by_hash[("pixels", pixels[iid])].add(split)
    if any(len(splits) > 1 for splits in by_hash.values()):
        raise ValueError("Duplicado entre particiones externas")
    for a, b in itertools.combinations(inventory, 2):
        if (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() <= 2:
            if assignment[a["image_id"]] != assignment[b["image_id"]]:
                raise ValueError("Par casi duplicado entre particiones externas")
    label_hashes, counts, metadata = {}, Counter(), Counter()
    hashes = {r["label_file"]: r["label_sha256"] for r in inventory}
    hashes["b1602e5f-IMG_6569.txt"] = sha(b"")
    import zlib
    with (pc1_reader(base) as objects, original_labels(base, temp) as labels,
          ZipFile(output, "x", allowZip64=True) as archive):
        for row in inventory:
            digest = row["image_sha256"]
            with objects(OBJECTS + digest) as f:
                image = f.read()
            if sha(image) != digest:
                raise ValueError("Imagen original incompatible: " + row["image_file"])
            metadata.update(png_metadata(image))
            archive.writestr("data/raw/images/" + row["image_file"], image, compress_type=ZIP_STORED)
        for name, expected in sorted(hashes.items()):
            data = labels(name)
            if [len(data), f"{zlib.crc32(data):08x}"] != crc[name]:
                raise ValueError("Bytes originales de etiqueta incompatibles: " + name)
            clean = normalized(data)
            label_hashes[name] = sha(clean)
            if label_hashes[name] != expected:
                raise ValueError("Huella de etiqueta incompatible: " + name)
            counts.update(line.split()[0].decode("ascii") for line in clean.splitlines())
            archive.writestr("data/raw/labels/" + name, data, compress_type=ZIP_DEFLATED)
        if counts != {"0": 2054, "1": 225, "2": 275}:
            raise ValueError(f"Conteos de anotación incompatibles: {counts}")
        digest = dataset_hash(inventory, label_hashes)
        if digest != read_json("dataset_validation.json")["dataset_hash"]:
            raise ValueError("Huella global distinta de la utilizada en el estudio")
        classes = ROOT / "configs" / "classes.txt"
        archive.write(classes, "data/raw/classes.txt", compress_type=ZIP_DEFLATED)
        for name in LOCK_FILES:
            archive.write(EVIDENCE / name, f"artifacts/v4/{name}", compress_type=ZIP_DEFLATED)
        audit = {"dataset_hash": digest, "outer_splits": dict(Counter(assignment.values())),
                 "label_classes": dict(counts), "images": 324, "labels": 325,
                 "png_metadata_file_counts": dict(metadata), "near_duplicates": read_json("near_duplicates.json")}
        archive.writestr("data/raw/auditoria.json", json.dumps(audit, indent=2, ensure_ascii=False), compress_type=ZIP_DEFLATED)
    print("Metadatos PNG por tipo:", dict(metadata))
    print("Los autores deben confirmar la autorización del fundo y revisar los metadatos antes de publicar.")


def write_checkpoints(base, output):
    with pc1_reader(base) as original_file, ZipFile(output, "x", allowZip64=True) as archive:
        for slug, v in sorted(read_json("checkpoints.json").items()):
            digest = v["sha256"]
            name = f"weights/final/{slug}.pt"
            with original_file(OBJECTS + digest) as f, archive.open(name, "w", force_zip64=True) as dest:
                h = hashlib.sha256()
                while data := f.read(COPY_SIZE):
                    h.update(data)
                    dest.write(data)
            if h.hexdigest() != digest:
                raise ValueError("Checkpoint distinto de la ejecución original: " + slug)
    print("Los checkpoints históricos son binarios serializados. Úselos solo si proceden del respaldo acreditado.")


def create(base, destination, action):
    path = destination / (DATASET if action == "dataset" else WEIGHTS)
    checksum = path.with_name(path.name + ".sha256")
    for target in (path, checksum):
        if target.exists():
            raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=destination, prefix="botrytis-recursos-") as d:
        temp = Path(d)
        output = temp / path.name
        if action == "dataset":
            write_dataset(base, output, temp)
        else:
            write_checkpoints(base, output)
        with ZipFile(output) as archive:
            if bad := archive.testzip():
                raise ValueError(f"Error de integridad ZIP: {bad}")
        digest, size = file_sha(output), output.stat().st_size
        # Exclusive publish even if another invocation created the target in the meantime.
        import os
        os.link(output, path)
        with checksum.open("x", encoding="ascii", newline="\n") as f:
            f.write(f"{digest}  {path.name}\n")
    print(f"{path}\n{size:,} bytes\nSHA-256 {digest}")


def installation_plan(archive, action):
    if action == "dataset":
        inventory = rows("dataset_inventory.csv")
        entries = {f"data/raw/images/{r['image_file']}": (r["image_sha256"], False) for r in inventory}
        entries.update({f"data/raw/labels/{r['label_file']}": (r["label_sha256"], True) for r in inventory})
        entries["data/raw/labels/b1602e5f-IMG_6569.txt"] = (sha(b""), True)
        entries["data/raw/classes.txt"] = (file_sha(ROOT / "configs/classes.txt"), False)
        entries["data/raw/auditoria.json"] = (None, False)
        entries.update({f"artifacts/v4/{n}": (file_sha(EVIDENCE / n), False) for n in LOCK_FILES})
    else:
        entries = {f"weights/final/{slug}.pt": (r["sha256"], False)
                   for slug, r in read_json("checkpoints.json").items()}
    paths = archive.namelist()
    if len(paths) != len(set(paths)) or set(paths) != set(entries):
        raise ValueError("El ZIP tiene archivos ausentes, repetidos o ajenos al manifiesto")
    return entries


def install(path, action):
    with ZipFile(path) as archive, tempfile.TemporaryDirectory(dir=ROOT, prefix=".instalacion-") as d:
        stage = Path(d)
        entries = installation_plan(archive, action)
        for name, (expected, normalize) in entries.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out, COPY_SIZE)
            digest = sha(normalized(target.read_bytes())) if normalize else file_sha(target)
            if expected and digest != expected:
                raise ValueError("Huella incorrecta: " + name)
            destination = ROOT / name
            if destination.exists() and file_sha(destination) != file_sha(target):
                raise FileExistsError(f"Se conserva el archivo existente: {destination}")
        for name in entries:
            destination = ROOT / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                import os
                os.link(stage / name, destination)
    print(f"Recursos verificados e instalados desde {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dataset", "pesos", "instalar-dataset", "instalar-pesos"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--salida", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.action.startswith("instalar-"):
        install(args.path.resolve(), args.action.removeprefix("instalar-"))
    else:
        create(args.path.resolve(), args.salida.resolve(), args.action)


if __name__ == "__main__":
    main()
