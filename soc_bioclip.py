"""Sea of Cortez BioCLIP 2 name-fixing step (attempted change, default OFF).

When FINFINDR_SOC_BIOCLIP=1 (or SOC_BIOCLIP=1 in the authenticated X-FinFindr-Eval-Flags
header), and:
  - region is "sea-of-cortez",
  - Grok returned a named answer (not "unsure" and not no_match),
  - Grok's pass-1 top confidence is "medium" or "low" (never "high", never "confident"),

BioCLIP 2 (imageomics/bioclip-2, image encoder only, fp32) encodes the uploaded photo and
compares it against precomputed species-average embeddings (centroids) restricted to Grok's
own candidates. It switches the top species to another of Grok's own candidates only when
the library's top candidate beats the runner-up among Grok's library candidates by a margin
of at least 0.04 (or 1.0 when only one candidate is in the library).

It never touches high/confident answers, never fills "not sure"/unsure answers with a name,
never raises certainty, and fails open on missing files or model errors.

All heavy ML libraries (torch, open_clip, safetensors, numpy) are imported lazily so that
when the flag is OFF, none of them are imported or loaded.
"""

import contextvars
import io
import json
import os
import re
import threading
import time

SOC_BIOCLIP_FLAG = "FINFINDR_SOC_BIOCLIP"
SOC_BIOCLIP_MARGIN = 0.05
SOC_BIOCLIP_MODEL_ID = "imageomics/bioclip-2"
SOC_BIOCLIP_REGION = "sea-of-cortez"
SOC_BIOCLIP_SYNONYMS = {
    "charadrius nivosus": "anarhynchus nivosus",
}

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CENTROIDS_PATH = os.path.join(_BASE_DIR, "data", "soc_bioclip2_centroids_r3.npz")
DEFAULT_CACHE_DIR = os.path.join(_BASE_DIR, ".bioclip_cache")

_STATE_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()
_CACHED_CENTROIDS = None
_CACHED_CENTROIDS_PATH = None
_CACHED_ENCODER = None
_CACHED_ENCODER_KEY = None


def normalize_species_name(name):
    """Canonical two-word lowercase species name matching round3/score_fresh_20261231.py."""
    cleaned = re.sub(r"\(.*?\)", "", name or "").lower()
    cleaned = " ".join(cleaned.replace(" cf. ", " ").replace(" aff. ", " ").split()[:2])
    return SOC_BIOCLIP_SYNONYMS.get(cleaned, cleaned)


def _truthy_env(name, default="0"):
    val = (os.environ.get(name, default) or default).strip().lower()
    return val in ("1", "true", "on", "yes")


def centroids_path():
    return (os.environ.get("FINFINDR_SOC_BIOCLIP_CENTROIDS") or "").strip() or DEFAULT_CENTROIDS_PATH


def cache_dir():
    return (os.environ.get("FINFINDR_SOC_BIOCLIP_CACHE_DIR") or "").strip() or DEFAULT_CACHE_DIR


def weights_path():
    explicit = (os.environ.get("FINFINDR_SOC_BIOCLIP_WEIGHTS") or "").strip()
    if explicit:
        return explicit
    return os.path.join(cache_dir(), "vision_fp32.safetensors")


def config_path():
    explicit = (os.environ.get("FINFINDR_SOC_BIOCLIP_CONFIG") or "").strip()
    if explicit:
        return explicit
    return os.path.join(cache_dir(), "open_clip_config.json")


def _reset_caches_for_tests():
    global _CACHED_CENTROIDS, _CACHED_CENTROIDS_PATH, _CACHED_ENCODER, _CACHED_ENCODER_KEY
    with _STATE_LOCK:
        _CACHED_CENTROIDS = None
        _CACHED_CENTROIDS_PATH = None
        _CACHED_ENCODER = None
        _CACHED_ENCODER_KEY = None


def load_centroids(path=None):
    """Load precomputed species centroids (normalized float32 vectors). Cached in process."""
    global _CACHED_CENTROIDS, _CACHED_CENTROIDS_PATH
    target = path or centroids_path()
    with _STATE_LOCK:
        if _CACHED_CENTROIDS is not None and _CACHED_CENTROIDS_PATH == target:
            return _CACHED_CENTROIDS
        if not os.path.isfile(target):
            raise FileNotFoundError(f"Centroid table not found: {target}")
        import numpy as np

        data = np.load(target, allow_pickle=False)
        species_arr = [normalize_species_name(str(s)) for s in data["species"].tolist()]
        centroids = np.asarray(data["centroids"], dtype=np.float32)
        if centroids.ndim != 2 or len(species_arr) != centroids.shape[0]:
            raise ValueError("Invalid centroid table dimensions")
        # Ensure L2 unit norm defensively.
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        centroids = centroids / (norms + 1e-12)
        species_to_idx = {s: i for i, s in enumerate(species_arr)}
        ref_counts = {}
        if "ref_counts" in data:
            counts_list = data["ref_counts"].tolist()
            ref_counts = {species_arr[i]: int(counts_list[i]) for i in range(len(species_arr))}
        table = {
            "species_to_idx": species_to_idx,
            "centroids": centroids,
            "ref_counts": ref_counts,
            "species_count": len(species_arr),
            "path": target,
        }
        _CACHED_CENTROIDS = table
        _CACHED_CENTROIDS_PATH = target
        return table


def download_dir():
    return os.path.join(cache_dir(), "hf_download")


def _read_safetensors_header(path):
    """Return (data_start_offset, header_dict) of a safetensors file without loading tensors."""
    import struct

    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise ValueError("truncated safetensors file")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > 100_000_000:
            raise ValueError("invalid safetensors header length")
        header = json.loads(fh.read(n).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    return 8 + n, header


def _fp16_bytes(raw, dtype):
    """Convert one tensor's raw bytes to little-endian float16 bytes."""
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").astype("<f2").tobytes()
        if dtype == "F16":
            return raw
        if dtype == "BF16":
            u32 = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
            return u32.view("<f4").astype("<f2").tobytes()
        raise ValueError(f"unsupported tensor dtype {dtype}")
    if dtype == "F16":
        return raw
    import struct

    if dtype == "BF16":
        raw = b"".join(b"\x00\x00" + raw[i:i + 2] for i in range(0, len(raw), 2))
        dtype = "F32"
    if dtype != "F32":
        raise ValueError(f"unsupported tensor dtype {dtype}")
    out = bytearray()
    for (bits,) in struct.iter_unpack("<I", raw):
        sign = (bits >> 16) & 0x8000
        exp = (bits >> 23) & 0xFF
        mant = bits & 0x7FFFFF
        if exp == 0xFF:
            half = sign | 0x7C00 | (0x200 if mant else 0)
        else:
            e = exp - 127 + 15
            if e >= 0x1F:
                half = sign | 0x7C00
            elif e <= 0:
                if e < -10:
                    half = sign
                else:
                    mant |= 0x800000
                    shift = 14 - e
                    half = sign | (mant >> shift)
                    rem = mant & ((1 << shift) - 1)
                    halfway = 1 << (shift - 1)
                    if rem > halfway or (rem == halfway and (half & 1)):
                        half += 1
            else:
                half = sign | (e << 10) | (mant >> 13)
                rem = mant & 0x1FFF
                if rem > 0x1000 or (rem == 0x1000 and (half & 1)):
                    half += 1
        out += struct.pack("<H", half & 0xFFFF)
    return bytes(out)


def extract_vision_fp16_streaming(full_path, out_path):
    """Write the visual.* tensors of a full checkpoint as float16, one tensor at a time.

    Reads the safetensors header, then reads, converts and writes each vision tensor
    separately, so peak memory is about one tensor (largest ~16 MiB), not the whole model.
    Writes to a temp file and renames it, so a partial file is never reused.
    """
    import struct

    data_start, header = _read_safetensors_header(full_path)
    names = sorted(k for k in header if k.startswith("visual."))
    if not names:
        raise ValueError("no visual.* tensors in checkpoint")
    out_header = {}
    offset = 0
    plan = []
    for k in names:
        info = header[k]
        shape = [int(x) for x in info["shape"]]
        count = 1
        for d in shape:
            count *= d
        start, end = info["data_offsets"]
        plan.append((k, info["dtype"], int(start), int(end), count))
        out_header[k[len("visual."):]] = {
            "dtype": "F16", "shape": shape, "data_offsets": [offset, offset + 2 * count],
        }
        offset += 2 * count
    header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    tmp_path = out_path + ".tmp"
    try:
        with open(full_path, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(header_bytes)))
            fout.write(header_bytes)
            for _k, dtype, start, end, count in plan:
                fin.seek(data_start + start)
                raw = fin.read(end - start)
                if len(raw) != end - start:
                    raise ValueError("truncated tensor data")
                data = _fp16_bytes(raw, dtype)
                if len(data) != 2 * count:
                    raise ValueError("tensor size mismatch")
                fout.write(data)
                del raw, data
        # Validate the written file before publishing it.
        _ds, written = _read_safetensors_header(tmp_path)
        if len([k for k in written if k != "__metadata__"]) != len(names):
            raise ValueError("extracted file is incomplete")
        if os.path.getsize(tmp_path) != 8 + len(header_bytes) + offset:
            raise ValueError("extracted file size mismatch")
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return len(names)



def extract_vision_fp32_streaming(full_path, out_path):
    """Copy the visual.* tensors of a full fp32 checkpoint, one tensor at a time.

    The source tensors must already be float32. They are copied byte for byte, so the
    vision tower is never produced by converting fp16 weights. Only visual.* tensors
    are written (the text tower is dropped). Peak memory is about one tensor.
    Writes to a temp file and renames it, so a partial file is never reused.
    """
    import struct

    data_start, header = _read_safetensors_header(full_path)
    names = sorted(k for k in header if k.startswith("visual."))
    if not names:
        raise ValueError("no visual.* tensors in checkpoint")
    out_header = {}
    offset = 0
    plan = []
    for k in names:
        info = header[k]
        if info["dtype"] != "F32":
            raise ValueError(f"vision tensor {k} is {info['dtype']}, expected F32")
        shape = [int(x) for x in info["shape"]]
        count = 1
        for d in shape:
            count *= d
        start, end = info["data_offsets"]
        if int(end) - int(start) != 4 * count:
            raise ValueError(f"vision tensor {k} size does not match float32")
        plan.append((k, int(start), int(end), count))
        out_header[k[len("visual."):]] = {
            "dtype": "F32", "shape": shape, "data_offsets": [offset, offset + 4 * count],
        }
        offset += 4 * count
    header_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    tmp_path = out_path + ".tmp"
    try:
        with open(full_path, "rb") as fin, open(tmp_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(header_bytes)))
            fout.write(header_bytes)
            for _k, start, end, count in plan:
                fin.seek(data_start + start)
                raw = fin.read(end - start)
                if len(raw) != end - start:
                    raise ValueError("truncated tensor data")
                fout.write(raw)
                del raw
        _ds, written = _read_safetensors_header(tmp_path)
        kept = [k for k in written if k != "__metadata__"]
        if len(kept) != len(names):
            raise ValueError("extracted file is incomplete")
        if any(written[k]["dtype"] != "F32" for k in kept):
            raise ValueError("extracted file is not float32")
        if os.path.getsize(tmp_path) != 8 + len(header_bytes) + offset:
            raise ValueError("extracted file size mismatch")
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return len(names)


def _delete_downloaded_checkpoint():
    """Delete the downloaded full checkpoint (snapshot symlink and blob) and its cache dir."""
    import shutil

    d = download_dir()
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)


SOC_BIOCLIP_FP32_SHA256 = "9317855c1e147545f83bf044bba97038677c46129f05652e9435c8ec2553ed25"
# One deadline for verifying cached weights, both downloads, extraction and final verification.
# 240 s job - 90 s leaves 150 s for Grok and the rest of the request.
SOC_BIOCLIP_DOWNLOAD_TIMEOUT_S = 90
SOC_BIOCLIP_AFTER_WEIGHTS_RESERVE_S = 30
_WEIGHTS_WORKER = None
_WEIGHTS_WORKER_LOCK = threading.Lock()
_REQUEST_DEADLINE = contextvars.ContextVar("soc_bioclip_request_deadline", default=None)


def _fp32_file_sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_WEIGHTS_CANCELLED = contextvars.ContextVar("soc_bioclip_weights_cancelled", default=None)


def _check_weights_cancelled():
    cancelled = _WEIGHTS_CANCELLED.get()
    if cancelled is not None and cancelled.is_set():
        raise TimeoutError("BioCLIP weights acquisition deadline expired")


def prepare_weights(request_time_left=None):
    """Acquire weights within one overall deadline. The caller fails open on timeout."""
    global _WEIGHTS_WORKER
    limit = float(SOC_BIOCLIP_DOWNLOAD_TIMEOUT_S)
    if request_time_left is None:
        deadline = _REQUEST_DEADLINE.get()
        if deadline is not None:
            request_time_left = deadline - time.monotonic()
    if request_time_left is not None:
        limit = min(limit, float(request_time_left) - SOC_BIOCLIP_AFTER_WEIGHTS_RESERVE_S)
    if limit <= 0:
        raise TimeoutError("BioCLIP weights acquisition has no time left in the request")

    with _WEIGHTS_WORKER_LOCK:
        if _WEIGHTS_WORKER is not None and _WEIGHTS_WORKER.is_alive():
            raise TimeoutError("previous BioCLIP weights acquisition is still running")
        box = {}
        cancelled = threading.Event()
        ctx = contextvars.copy_context()

        def work():
            _WEIGHTS_CANCELLED.set(cancelled)
            try:
                box["value"] = _prepare_weights_impl()
            except BaseException as exc:
                box["error"] = exc
                if cancelled.is_set():
                    _delete_downloaded_checkpoint()

        thread = threading.Thread(target=lambda: ctx.run(work), daemon=True, name="bioclip-weights")
        _WEIGHTS_WORKER = thread
        thread.start()
    thread.join(limit)
    if thread.is_alive():
        cancelled.set()
        raise TimeoutError("BioCLIP weights acquisition exceeded %s seconds" % round(limit, 3))
    if "error" in box:
        raise box["error"]
    return box["value"]


def _prepare_weights_impl():
    """Make sure image-only fp32 weights and the config exist locally (first load only).

    Reuses vision_fp32.safetensors + open_clip_config.json when both are present.
    Otherwise downloads imageomics/bioclip-2 from Hugging Face into the cache dir,
    copies the vision fp32 weights by streaming, then deletes the full checkpoint.
    Returns a dict of timings and the source used.
    """
    w_path = weights_path()
    c_path = config_path()
    info = {"weights_source": "cached", "download_ms": 0, "extract_ms": 0, "full_checkpoint_deleted": False}
    if os.path.isfile(w_path) and os.path.isfile(c_path) and os.path.getsize(w_path) > 0:
        if _fp32_file_sha256(w_path) == SOC_BIOCLIP_FP32_SHA256:
            _delete_downloaded_checkpoint()  # clean up a leftover full checkpoint, if any
            return info
        # Cached file does not match the known fp32 vision weights. Do not reuse it.
        try:
            os.remove(w_path)
        except OSError:
            pass
    explicit = bool((os.environ.get("FINFINDR_SOC_BIOCLIP_WEIGHTS") or "").strip())
    if explicit:
        raise FileNotFoundError("FINFINDR_SOC_BIOCLIP_WEIGHTS is set but the weights file is missing")

    os.makedirs(cache_dir(), exist_ok=True)
    t0 = time.monotonic()
    from huggingface_hub import hf_hub_download

    dl = download_dir()
    os.makedirs(dl, exist_ok=True)
    try:
        cfg_src = hf_hub_download(
            repo_id=SOC_BIOCLIP_MODEL_ID, filename="open_clip_config.json", cache_dir=dl,
        )
        _check_weights_cancelled()
        full_src = hf_hub_download(
            repo_id=SOC_BIOCLIP_MODEL_ID, filename="open_clip_model.safetensors", cache_dir=dl,
        )
        _check_weights_cancelled()
        info["download_ms"] = int(round((time.monotonic() - t0) * 1000))

        t1 = time.monotonic()
        import shutil

        cfg_tmp = c_path + ".tmp"
        shutil.copyfile(cfg_src, cfg_tmp)
        os.replace(cfg_tmp, c_path)
        extract_vision_fp32_streaming(os.path.realpath(full_src), w_path)
        if _fp32_file_sha256(w_path) != SOC_BIOCLIP_FP32_SHA256:
            try:
                os.remove(w_path)
            except OSError:
                pass
            raise ValueError("extracted fp32 weights failed sha256 check")
        info["extract_ms"] = int(round((time.monotonic() - t1) * 1000))
        info["weights_source"] = "downloaded_and_extracted"
    except Exception:
        _delete_downloaded_checkpoint()
        raise
    _delete_downloaded_checkpoint()
    info["full_checkpoint_deleted"] = not os.path.isdir(dl)
    return info


def _file_backed_weight_ranges(module, w_file):
    """Return whole pages whose tensor data comes directly from the fp32 weights file.

    Only unchanged, private mappings of that file are eligible. Discarding these
    pages from the process is safe: the next access reads the same bytes again.
    """
    import sys

    if not sys.platform.startswith("linux"):
        return []
    try:
        import mmap

        st = os.stat(w_file)
        mappings = []
        with open("/proc/self/maps", "r", encoding="utf-8", errors="surrogateescape") as fh:
            for line in fh:
                parts = line.split(None, 5)
                if len(parts) < 5 or parts[1] != "rw-p":
                    continue
                major, minor = parts[3].split(":")
                if (int(major, 16), int(minor, 16), int(parts[4])) != (
                    os.major(st.st_dev), os.minor(st.st_dev), st.st_ino
                ):
                    continue
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                mappings.append((lo, hi))
        page = mmap.PAGESIZE
        ranges = []
        if not mappings:
            return ranges
        for t in list(module.parameters()) + list(module.buffers()):
            if t.is_meta or t.requires_grad or not t.is_contiguous() or t.numel() == 0:
                continue
            lo = t.data_ptr()
            hi = lo + t.numel() * t.element_size()
            if any(a <= lo and hi <= b for a, b in mappings):
                start = ((lo + page - 1) // page) * page
                end = (hi // page) * page
                if end > start:
                    ranges.append((start, end - start))
        return ranges
    except Exception:
        return []


def _release_unused_heap():
    """Collect unused load-time objects and return free glibc heap memory."""
    import gc

    gc.collect()
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            trim(0)
    except Exception:
        pass


def load_encoder():
    """Load BioCLIP 2 image encoder only in fp32 on CPU (1 thread). Cached in process.

    Weights are read from an fp32 file. An fp16 file is rejected rather than converted.
    """
    global _CACHED_ENCODER, _CACHED_ENCODER_KEY
    key = (weights_path(), config_path())
    with _STATE_LOCK:
        if _CACHED_ENCODER is not None and _CACHED_ENCODER_KEY == key:
            return _CACHED_ENCODER

        t0 = time.monotonic()
        import numpy as np
        import torch
        from dataclasses import asdict
        from open_clip import model as ocm
        from open_clip.transform import PreprocessCfg, image_transform_v2, merge_preprocess_dict
        from PIL import Image
        from safetensors import safe_open

        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        prep_info = prepare_weights()
        w_file, c_file = weights_path(), config_path()
        with open(c_file, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)

        model_cfg = cfg["model_cfg"]
        with torch.device("meta"):
            vision = ocm._build_vision_tower(
                model_cfg["embed_dim"],
                model_cfg["vision_cfg"],
                quick_gelu=model_cfg.get("quick_gelu", False),
            )
        vision.eval()
        vision.requires_grad_(False)

        # Stream the fp32 weights in one tensor at a time (assign=True swaps in each tensor).
        # Do not convert: a non-fp32 tensor is an error, never an in-memory fp16-to-fp32 cast.
        with safe_open(w_file, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensor = f.get_tensor(k)
                if tensor.dtype != torch.float32:
                    raise ValueError(f"weights tensor {k} is {tensor.dtype}, expected float32")
                vision.load_state_dict({k: tensor}, strict=False, assign=True)
                del tensor
        bad = [n for n, t in list(vision.named_parameters()) + list(vision.named_buffers()) if not t.is_meta and t.dtype != torch.float32]
        if bad:
            raise ValueError(f"vision encoder is not float32: {len(bad)} tensors")
        missing = [n for n, t in list(vision.named_parameters()) + list(vision.named_buffers()) if t.is_meta]
        if missing:
            raise ValueError(f"vision weights incomplete: {len(missing)} tensors missing")
        vision.eval()
        vision.requires_grad_(False)

        prep = merge_preprocess_dict(asdict(PreprocessCfg()), cfg["preprocess_cfg"])
        prep["size"] = (224, 224)
        transform = image_transform_v2(PreprocessCfg(**prep), is_train=False)

        # Release file-backed weight pages after each transformer block finishes.
        # Values are unchanged; subsequent requests fault the pages back in.
        release_weights = lambda ranges: None
        remaining_ranges = []
        retained_tensors = []
        try:
            import ctypes
            import mmap

            blocks = list(vision.transformer.resblocks)
            block_ranges = [_file_backed_weight_ranges(block, w_file) for block in blocks]
            all_ranges = _file_backed_weight_ranges(vision, w_file)
            if all_ranges:
                madvise = ctypes.CDLL(None, use_errno=True).madvise
                madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
                madvise.restype = ctypes.c_int

                def release_weights(ranges):
                    for start, length in ranges:
                        try:
                            madvise(start, length, mmap.MADV_DONTNEED)
                        except Exception:
                            return

                block_set = {r for group in block_ranges for r in group}
                remaining_ranges = [r for r in all_ranges if r not in block_set]
                # Keep the mapped tensors alive for as long as the hooks use their addresses.
                retained_tensors = list(vision.parameters()) + list(vision.buffers())

                def add_release_hook(block, ranges):
                    def hook(module, inputs, output):
                        release_weights(ranges)
                    block.register_forward_hook(hook, always_call=True)

                for block, ranges in zip(blocks, block_ranges):
                    if ranges:
                        add_release_hook(block, ranges)
                del block, ranges
        except Exception:
            # Memory cleanup is optional and must not prevent inference.
            pass

        release_weights(remaining_ranges)
        del cfg, model_cfg, prep
        if "all_ranges" in locals():
            del all_ranges
        if "block_ranges" in locals():
            del block_ranges
        if "block_set" in locals():
            del block_set
        _release_unused_heap()

        load_ms = int(round((time.monotonic() - t0) * 1000))

        def encode_jpeg(jpeg_bytes):
            enc_t0 = time.monotonic()
            with Image.open(io.BytesIO(jpeg_bytes)) as img:
                rgb = img.convert("RGB")
                tensor = transform(rgb).unsqueeze(0).to(dtype=torch.float32)
            with _INFER_LOCK:
                try:
                    with torch.inference_mode():
                        feat = vision(tensor)
                finally:
                    release_weights(remaining_ranges)
            vec = feat.to(dtype=torch.float32).squeeze(0).cpu().numpy()
            vec = vec / (float(np.linalg.norm(vec)) + 1e-12)
            enc_ms = int(round((time.monotonic() - enc_t0) * 1000))
            return vec.astype(np.float32), enc_ms

        bundle = {
            "encode": encode_jpeg,
            "dtype": "fp32",
            "load_ms": load_ms,
            "weights_file": w_file,
            "weights_source": prep_info["weights_source"],
            "download_ms": prep_info["download_ms"],
            "extract_ms": prep_info["extract_ms"],
            "loaded_at": time.monotonic(),
        }
        _CACHED_ENCODER = bundle
        _CACHED_ENCODER_KEY = key
        return bundle


def preload_if_enabled(logger=None):
    """Preload centroids and BioCLIP 2 vision encoder once at startup ONLY when env flag is ON."""
    if not _truthy_env(SOC_BIOCLIP_FLAG, "0"):
        return False
    if not _truthy_env("FINFINDR_SOC_BIOCLIP_PRELOAD", "1"):
        return False
    try:
        t0 = time.monotonic()
        table = load_centroids()
        enc = load_encoder()
        total_ms = int(round((time.monotonic() - t0) * 1000))
        if logger:
            logger.info(
                "soc_bioclip preloaded species=%d load_ms=%d total_ms=%d",
                table["species_count"], enc["load_ms"], total_ms,
            )
        return True
    except Exception as exc:
        if logger:
            logger.warning("soc_bioclip preload failed (will fail open): %s", exc)
        return False


def skip_meta(reason, region_id="", before_species="", before_certainty="", grok_top_conf=""):
    return {
        "enabled": True,
        "model": SOC_BIOCLIP_MODEL_ID,
        "dtype": "fp32",
        "margin_threshold": SOC_BIOCLIP_MARGIN,
        "region": region_id or "",
        "before_species": before_species or "",
        "after_species": before_species or "",
        "before_certainty": before_certainty or "",
        "after_certainty": before_certainty or "",
        "grok_top_confidence": grok_top_conf or "",
        "outcome": "skipped",
        "reason": reason,
        "changed": False,
        "candidates_considered": [],
        "candidates_in_library": [],
        "scores": {},
        "top_species": "",
        "top_score": None,
        "runner_up_species": "",
        "runner_up_score": None,
        "margin": None,
        "load_ms": 0,
        "weights_source": "",
        "download_ms": 0,
        "extract_ms": 0,
        "encode_ms": 0,
        "match_ms": 0,
        "total_ms": 0,
    }


def _extract_grok_candidates(model_candidates, shown):
    """Return (grok_candidates_list, grok_top_confidence) from pass-1 model_candidates.

    Matches score_fresh_20261231.py: prefers grok-4.7's pass-1 candidate list, then any
    other Grok model in model_candidates, falling back to shown.
    """
    mc = model_candidates if isinstance(model_candidates, dict) else {}
    chosen = None
    if isinstance(mc.get("grok-4.7"), dict) and mc["grok-4.7"].get("candidates"):
        chosen = mc["grok-4.7"]["candidates"]
    else:
        for model_name, entry in mc.items():
            if "grok" in str(model_name).lower() and isinstance(entry, dict) and entry.get("candidates"):
                chosen = entry["candidates"]
                break
    if chosen:
        top_conf = str((chosen[0] or {}).get("confidence") or "").strip().lower()
        return list(chosen), top_conf
    if shown:
        top_conf = str((shown[0] or {}).get("confidence") or "").strip().lower()
        return list(shown), top_conf
    return [], ""


def run_name_fix(
    jpeg_bytes,
    region_id,
    shown,
    certainty,
    no_match=False,
    model_candidates=None,
    identify_confidence_before_verify=None,
    leading_before_verify="",
    encoder=None,
    centroid_table=None,
):
    """Run the Sea of Cortez BioCLIP 2 name-fixing step.

    Returns (chosen_candidate_or_None, meta_dict).
    - When chosen_candidate_or_None is None, the caller keeps Grok's answer unchanged.
    - When it is a dict, the caller switches the top answer to that candidate (never
      raising certainty and never filling an unsure answer).
    """
    t_start = time.monotonic()
    shown = list(shown or [])
    before_species = ""
    if not no_match and shown and isinstance(shown[0], dict):
        before_species = str(shown[0].get("scientific_name") or "").strip()

    grok_cands, grok_top_conf = _extract_grok_candidates(model_candidates, shown)
    id_conf_map = identify_confidence_before_verify if isinstance(identify_confidence_before_verify, dict) else {}
    if not grok_top_conf and leading_before_verify:
        grok_top_conf = str(id_conf_map.get(leading_before_verify.lower()) or "").strip().lower()

    meta = skip_meta(
        reason="",
        region_id=region_id,
        before_species=before_species,
        before_certainty=certainty,
        grok_top_conf=grok_top_conf,
    )

    def finish(outcome, reason, winner=None):
        meta["outcome"] = outcome
        meta["reason"] = reason
        meta["total_ms"] = int(round((time.monotonic() - t_start) * 1000))
        return winner, meta

    # Gate 1: Sea of Cortez only.
    if (region_id or "").strip().lower() != SOC_BIOCLIP_REGION:
        return finish("skipped", "not_sea_of_cortez")

    # Gate 2: Must have a named answer.
    if no_match or not shown or not before_species:
        return finish("skipped", "no_named_answer")

    # Gate 3: Never fill "not sure" / unsure answers.
    if (certainty or "").strip().lower() == "unsure":
        return finish("skipped", "unsure_untouched")

    # Gate 4: Never touch confident / high answers.
    if (certainty or "").strip().lower() == "confident":
        return finish("skipped", "high_or_confident_untouched")
    if grok_top_conf == "high":
        return finish("skipped", "high_confidence_untouched")
    before_raw_conf = str(id_conf_map.get(before_species.lower()) or "").strip().lower()
    if before_raw_conf == "high":
        return finish("skipped", "high_confidence_untouched")
    if grok_top_conf not in ("medium", "low"):
        return finish("skipped", "confidence_not_eligible")

    # Gate 5: Candidate-restricted to Grok's own candidates.
    cand_by_norm = {}
    considered = []
    for cand in grok_cands:
        if not isinstance(cand, dict):
            continue
        norm = normalize_species_name(cand.get("scientific_name") or cand.get("name") or "")
        if norm and norm not in cand_by_norm:
            cand_by_norm[norm] = cand
            considered.append(norm)
    meta["candidates_considered"] = list(considered)
    if not considered:
        return finish("skipped", "no_candidates")

    # Load centroid table (fail open on missing/corrupt file).
    try:
        table = centroid_table if centroid_table is not None else load_centroids()
        species_to_idx = table["species_to_idx"]
        centroids = table["centroids"]
    except Exception as exc:
        meta["error"] = type(exc).__name__
        return finish("error", "centroids_unavailable")

    in_lib = [n for n in considered if n in species_to_idx]
    meta["candidates_in_library"] = list(in_lib)
    if not in_lib:
        return finish("skipped", "no_candidates_in_library")

    # Load and run image encoder (fail open on error).
    try:
        if encoder is not None:
            photo_emb, encode_ms = encoder(jpeg_bytes)
            load_ms = 0
        else:
            enc_bundle = load_encoder()
            # Report load/download/extract time only on the request that loaded the model.
            fresh = enc_bundle.get("loaded_at", 0) >= t_start
            load_ms = enc_bundle["load_ms"] if fresh else 0
            meta["weights_source"] = enc_bundle.get("weights_source", "") if fresh else "loaded"
            meta["download_ms"] = int(enc_bundle.get("download_ms", 0)) if fresh else 0
            meta["extract_ms"] = int(enc_bundle.get("extract_ms", 0)) if fresh else 0
            photo_emb, encode_ms = enc_bundle["encode"](jpeg_bytes)
        meta["load_ms"] = int(load_ms)
        meta["encode_ms"] = int(encode_ms)
    except Exception as exc:
        meta["error"] = type(exc).__name__
        return finish("error", "encoder_unavailable")

    # Compute cosine similarity against each library candidate centroid.
    try:
        t_match = time.monotonic()
        scores = {}
        for norm in in_lib:
            idx = species_to_idx[norm]
            c_vec = centroids[idx]
            # Works for both numpy arrays and plain Python sequences (e.g. unit test mocks).
            if hasattr(photo_emb, "dot") and hasattr(c_vec, "shape"):
                sc = float(photo_emb.dot(c_vec))
            else:
                sc = float(sum(float(a) * float(b) for a, b in zip(photo_emb, c_vec)))
            scores[norm] = sc
        meta["match_ms"] = int(round((time.monotonic() - t_match) * 1000))
    except Exception as exc:
        meta["error"] = type(exc).__name__
        return finish("error", "score_failed")

    meta["scores"] = {k: round(v, 6) for k, v in scores.items()}

    # Rank candidates by descending similarity (Python sort is stable on ties).
    order = sorted(in_lib, key=lambda n: -scores[n])
    pick = order[0]
    top_score = scores[pick]
    if len(order) > 1:
        runner_up = order[1]
        runner_up_score = scores[runner_up]
        margin = float(top_score - runner_up_score)
    else:
        runner_up = ""
        runner_up_score = None
        margin = 1.0

    meta["top_species"] = pick
    meta["top_score"] = round(float(top_score), 6)
    meta["runner_up_species"] = runner_up
    meta["runner_up_score"] = round(float(runner_up_score), 6) if runner_up_score is not None else None
    meta["margin"] = round(float(margin), 6)

    # Gate 6: Margin >= 0.04 required to switch a named answer (variant A).
    if margin < SOC_BIOCLIP_MARGIN:
        return finish("kept", "below_margin")

    # Gate 7: Same species -> no change.
    if pick == normalize_species_name(before_species):
        return finish("kept", "same_species")

    # Switch to Grok's winning candidate.
    winner_cand = None
    for item in shown:
        if isinstance(item, dict) and normalize_species_name(item.get("scientific_name") or "") == pick:
            winner_cand = dict(item)
            break
    if winner_cand is None:
        src = cand_by_norm[pick]
        winner_cand = {
            "scientific_name": src.get("scientific_name") or src.get("name") or pick,
            "common_name": src.get("common_name") or "",
            "confidence": src.get("confidence") or "medium",
            "trait": src.get("trait") or "",
            "off_list": bool(src.get("off_list")),
            "reference_photo": src.get("reference_photo"),
        }

    meta["after_species"] = str(winner_cand.get("scientific_name") or "").strip()
    meta["changed"] = True
    return finish("switched", "margin_met", winner=winner_cand)
