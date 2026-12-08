"""Download, identify and validate instances from the pinned Petrobras tree."""

import base64
import configparser
import hashlib
import http.client
import json
import os
import re
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np


UPSTREAM = "https://github.com/petrobras/3W.git"
COMMIT = "bfa7a6480c16fc14c81e64a5139080a1c6b80980"
VERSION = "2.0.0"
REAL = re.compile(r"(WELL-\d+)_(\d{14})\.parquet")
EXTRA = re.compile(r"(SIMULATED|DRAWN)_\d+\.parquet")
METADATA = ("dataset/dataset.ini", "dataset/README.md", "dataset/LICENSE-CC-BY",
            "3W_DATASET_STRUCTURE.md", "CITATION.md", "LICENSE.md")
SAMPLES = (
    "dataset/0/WELL-00002_20131214190030.parquet",
    "dataset/2/WELL-00011_20140530083203.parquet",
    "dataset/4/WELL-00002_20140121070214.parquet",
    "dataset/1/DRAWN_00008.parquet",
    "dataset/6/SIMULATED_00119.parquet",
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w",
                                     encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def identity(relative):
    path = Path(relative)
    event = int(path.parent.name)
    if match := REAL.fullmatch(path.name):
        return event, "real", match[1]
    if match := EXTRA.fullmatch(path.name):
        return event, {"SIMULATED": "simulated", "DRAWN": "drawn"}[match[1]], None
    raise ValueError(f"Unexpected instance filename: {relative}")


def read_config(root):
    config = configparser.ConfigParser()
    config.optionxform = str
    with (root / "dataset/dataset.ini").open(encoding="utf-8") as stream:
        config.read_file(stream)
    if config["VERSION"]["DATASET"] != VERSION:
        raise ValueError(f"Expected 3W Dataset {VERSION}")
    names = config["EVENTS"]["NAMES"].replace("\n", "").split(",")
    offset = config["EVENTS"].getint("TRANSIENT_OFFSET")
    events = {}
    phases = {}
    for name in map(str.strip, names):
        section = config[name]
        label = section.getint("LABEL")
        events[label] = section["DESCRIPTION"]
        phases[label] = "normal" if name == "NORMAL" else "anomaly"
        if section.getboolean("TRANSIENT", fallback=False):
            phases[label + offset] = "transient"
    properties = config["PARQUET_FILE_PROPERTIES"]
    sensors = {name: properties[name] for name in properties if name not in {
        "timestamp", "class", "state"
    }}
    return events, phases, sensors


def git_call(root, *args, **kwargs):
    command = ["git"]
    if os.name == "nt":
        command.extend(["-c", "http.sslBackend=openssl"])
    return subprocess.run([*command, f"--git-dir={root / 'upstream.git'}", *args],
                          check=True, timeout=90, **kwargs)


def git_tree(root):
    repo = root / "upstream.git"
    if not (repo / "HEAD").exists():
        repo.mkdir(parents=True, exist_ok=True)
        git_call(root, "init", "--bare", stdout=subprocess.DEVNULL)
    try:
        listing = git_call(root, "ls-tree", "-r", "-z", COMMIT,
                           capture_output=True).stdout
    except subprocess.CalledProcessError:
        git_call(root, "fetch", "--depth=1", "--filter=blob:none", "--no-tags",
                 UPSTREAM, COMMIT)
        listing = git_call(root, "ls-tree", "-r", "-z", COMMIT,
                           capture_output=True).stdout
    files = {}
    for entry in listing.decode("utf-8").split("\0"):
        if entry:
            details, name = entry.split("\t", 1)
            _, kind, oid = details.split()
            if kind == "blob" and (name in METADATA or (
                name.startswith("dataset/") and name.endswith(".parquet")
            )):
                files[name] = oid
    if not set(METADATA).issubset(files):
        raise ValueError("Pinned tree is missing official metadata")
    return files


def checksum(content):
    return (hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest(),
            hashlib.sha256(content).hexdigest())


def invalid_sensor(name, values):
    """Flag documented valve-domain violations and gross pressure/temperature artifacts."""
    valid = np.isfinite(values)
    if name.startswith("ESTADO-"):
        return valid & ~np.isin(values, [0, 0.5, 1])
    if name.startswith("ABER-"):
        return valid & ((values < 0) | (values > 100))
    if name.startswith("P-") or name == "PT-P":
        return valid & (np.abs(values) > 1e12)
    if name.startswith("T-"):
        return valid & ((values < -273.15) | (values > 1e5))
    return np.zeros(len(values), dtype=bool)


def store_blob(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(content)
    temp = Path(stream.name)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fetch_files(root, tree, paths, full, workers):
    def fetch(name):
        path = root / name
        content = path.read_bytes() if path.exists() else b""
        oid = tree[name]
        if checksum(content)[0] != oid:
            content = download_blob(name, oid, full)
            store_blob(path, content)
        return {"path": name, "git_blob": oid, "sha256": checksum(content)[1],
                "bytes": len(content)}

    files, failures = [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch, name): name for name in paths}
        for job in as_completed(pending):
            try:
                files.append(job.result())
                if full and len(files) % 100 == 0:
                    print(f"Verified {len(files)}/{len(paths)} files", flush=True)
            except (OSError, ValueError) as error:
                failures[pending[job]] = str(error)
    if failures:
        write_json(root / "download-errors.json", failures)
        raise OSError(f"{len(failures)} files could not be verified. "
                      f"See {root / 'download-errors.json'}")
    return sorted(files, key=lambda item: item["path"])


def download_blob(name, oid, full):
    raw = f"https://raw.githubusercontent.com/petrobras/3W/{COMMIT}/{name}"
    api = f"https://api.github.com/repos/petrobras/3W/git/blobs/{oid}"
    urls = (raw, api, raw) if full else (api, raw, api)
    errors = []
    for url in urls:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "EnergyIntel/0.1"})
            with urllib.request.urlopen(request, timeout=25) as response:
                content = response.read()
            if url == api:
                content = base64.b64decode(json.loads(content)["content"])
            if checksum(content)[0] != oid:
                raise ValueError("Git blob hash mismatch")
            return content
        except (OSError, ValueError, KeyError, http.client.HTTPException) as error:
            errors.append(f"{url}: {error!r}")
    raise OSError(" | ".join(errors))


def unpack_archive(root, archive, tree, paths):
    """Import only requested paths whose bytes match the pinned Git tree."""
    metadata_roots = {Path(name).name: name for name in METADATA if name.startswith("dataset/")}
    allowed = set(paths)

    def import_entry(name, read):
        parts = name.replace("\\", "/").split("/")
        candidates = ["/".join(parts[index:]) for index in range(len(parts))]
        if len(parts) >= 2 and parts[-2].isdigit():
            candidates.append("dataset/" + "/".join(parts[-2:]))
        if parts[-1] in metadata_roots:
            candidates.append(metadata_roots[parts[-1]])
        for candidate in candidates:
            if candidate in allowed:
                target = root / candidate
                if target.is_file() and checksum(target.read_bytes())[0] == tree[candidate]:
                    continue
                content = read()
                if checksum(content)[0] == tree[candidate]:
                    store_blob(target, content)
                    return

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as package:
            for entry in package.infolist():
                if not entry.is_dir():
                    import_entry(entry.filename, lambda: package.read(entry))
    else:
        with tarfile.open(archive, "r|*") as package:
            for entry in package:
                if entry.isfile():
                    with package.extractfile(entry) as stream:
                        import_entry(entry.name, stream.read)


def download(root, full=False, workers=12, archive=None):
    tree = git_tree(root)
    instances = [name for name in tree if name.endswith(".parquet")]
    paths = instances if full else SAMPLES
    paths = [*METADATA, *paths]
    if archive:
        unpack_archive(root, archive, tree, paths)
    files = fetch_files(root, tree, paths, full, workers)
    read_config(root)
    result = {
        "version": VERSION, "upstream_commit": COMMIT, "upstream": UPSTREAM,
        "data_license": "CC-BY-4.0", "scope": "full" if full else "sample",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "expected_parquet_files": len(instances), "files": files,
    }
    write_json(root / ("manifest.json" if full else "manifest-sample.json"), result)
    return result


def validate_parquet(root, report):
    manifest = json.loads((root / "manifest-sample.json").read_text(encoding="utf-8"))
    if manifest["upstream_commit"] != COMMIT or manifest["version"] != VERSION:
        raise ValueError("Phase 0 manifest does not match the pinned dataset")
    events, phases, sensors = read_config(root)
    samples = []
    for entry in manifest["files"]:
        file = root / entry["path"]
        if checksum(file.read_bytes()) != (entry["git_blob"], entry["sha256"]):
            raise ValueError(f"Unverified local file: {file}")
        if file.suffix != ".parquet":
            continue
        event, source, well = identity(entry["path"])
        parquet = pq.ParquetFile(file)
        table = parquet.read()
        expected = {"timestamp", "class", "state", *sensors}
        if set(table.column_names) != expected or not table.num_rows:
            raise ValueError(f"Unexpected schema or empty instance: {file}")
        if not pa.types.is_timestamp(table.schema.field("timestamp").type):
            raise ValueError(f"Invalid time index: {file}")
        time = table["timestamp"]
        index = (table.schema.pandas_metadata or {}).get("index_columns")
        if index != ["timestamp"] or time.null_count:
            raise ValueError(f"Missing or invalid pandas timestamp index: {file}")
        labels = Counter(table["class"].to_pylist())
        if event not in events or not set(labels).difference({None}).issubset(phases):
            raise ValueError(f"Unknown event or label: {file}")
        samples.append({**entry, "event": event, "event_name": events[event],
                        "source": source, "well": well, "rows": table.num_rows,
                        "first": str(time[0].as_py()), "last": str(time[-1].as_py()),
                        "class": dict(labels), "state": dict(Counter(table["state"].to_pylist())),
                        "compression": parquet.metadata.row_group(0).column(0).compression,
                        "schema": {field.name: str(field.type) for field in table.schema}})
    if not any(item["source"] == "real" for item in samples):
        raise ValueError("Phase 0 requires a verified real well instance")
    result = {"version": VERSION, "upstream_commit": COMMIT, "pyarrow": pa.__version__,
              "phase_mapping": phases, "samples": samples}
    write_json(report, result)
    return result
