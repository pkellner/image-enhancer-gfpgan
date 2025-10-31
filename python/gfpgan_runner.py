import argparse
import base64
import io
import json
import os
import re
import ssl
import sys
import urllib.request
import time
import resource
from pathlib import Path
from typing import Optional, Tuple

os.environ.setdefault('PYTHONWARNINGS', 'ignore')

# Fix SSL certificate issues on macOS - GFPGAN needs to download models
try:
    import certifi
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    urllib.request.install_opener(urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl_context)
    ))
except ImportError:
    # Fallback: disable SSL verification (not recommended for production)
    ssl._create_default_https_context = ssl._create_unverified_context

def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--job', required=True)
    p.add_argument('--json', required=True)
    p.add_argument('--out', required=True)
    return p.parse_args()

def is_data_url(s: str) -> bool:
    return isinstance(s, str) and s.startswith('data:') and ';base64,' in s

def decode_data_url(data_url: str) -> Tuple[bytes, str]:
    # returns (bytes, mime)
    m = re.match(r'^data:([^;]+);base64,(.*)$', data_url, re.IGNORECASE | re.DOTALL)
    if not m:
        raise ValueError('invalid data URL')
    mime = m.group(1)
    b64 = m.group(2)
    try:
        data = base64.b64decode(b64, validate=True)
    except Exception as exc:
        raise ValueError(f'base64 decode failed: {exc}')
    return data, mime

def load_image(data: bytes):
    """Decode bytes to RGB numpy array and correct EXIF orientation.

    Tries OpenCV first for robustness and speed, then Pillow. After decode,
    we use Pillow's exif_transpose to maintain the original orientation.
    """
    import numpy as np
    from PIL import Image, ImageFile, ImageOps
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    # First, try OpenCV for decode
    try:
        import cv2
        arr = np.frombuffer(data, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img_bgr is None:
            raise ValueError('cv2.imdecode returned None')
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    except Exception as exc:
        eprint(f'OpenCV decode failed, falling back to Pillow: {exc}')
        # Decode with Pillow
        im = Image.open(io.BytesIO(data)).convert('RGB')
        return np.array(ImageOps.exif_transpose(im))

    # Correct orientation using Pillow EXIF
    try:
        im_for_exif = Image.open(io.BytesIO(data))
        im_oriented = ImageOps.exif_transpose(im_for_exif).convert('RGB')
        return np.array(im_oriented)
    except Exception:
        # If EXIF parse fails, return the OpenCV decoded image as-is
        return img_rgb

def select_device() -> str:
    try:
        import torch
        return 'mps' if torch.backends.mps.is_available() else 'cpu'
    except Exception:
        return 'cpu'

def build_bg_upsampler(name: Optional[str], device: str, model_name: Optional[str], tile: Optional[int]):
    if not name or name == 'none':
        return None
    try:
        from realesrgan import RealESRGANer
        # Use general x4 model; GFPGAN will paste back, this is for background upsampling
        upsampler = RealESRGANer(
            scale=4,
            model_path=None,
            model=(model_name or 'realesr-general-x4v3'),
            tile=int(tile or 0),
            tile_pad=10,
            pre_pad=0,
            half=False,
            device=device,
        )
        return upsampler
    except Exception as exc:
        eprint(f'Failed to init RealESRGAN, continuing without bg upsampler: {exc}')
        return None

def _looks_like_bad_download(p: Path) -> bool:
    try:
        if not p.exists():
            return True
        if p.stat().st_size < 10 * 1024 * 1024:  # clearly too small for weights
            return True
        with open(p, 'rb') as f:
            head = f.read(256)
        l = head.strip().lower()
        if l.startswith(b'version https://git-lfs.github.com/spec/v1'):
            return True  # LFS pointer file
        if l.startswith(b'<!doctype html') or l.startswith(b'<html'):
            return True  # downloaded an HTML page instead of weights
        return False
    except Exception:
        return True


def ensure_gfpgan_model(version: Optional[str]) -> str:
    """Download GFPGAN weights to a local cache if missing and return the path.

    GFPGANer in this pinned version expects a concrete file path. We keep
    downloads under ~/.cache/gfpgan.
    """
    # Map common aliases → canonical filename and URLs
    wanted = (version or 'GFPGANv1.4').replace('GFPGAN', 'GFPGAN')
    if wanted.lower() in {'v1.3', 'gfpganv1.3'}:
        filename = 'GFPGANv1.3.pth'
        candidate_urls = [
            'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth',
        ]
    else:
        # default and most common
        filename = 'GFPGANv1.4.pth'
        candidate_urls = [
            'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth',
            'https://raw.githubusercontent.com/TencentARC/GFPGAN/master/experiments/pretrained_models/GFPGANv1.4.pth',
            # Additional mirrors to avoid LFS pointer/HTML issues
            'https://huggingface.co/TencentARC/GFPGAN/resolve/main/weights/GFPGANv1.4.pth?download=true',
        ]

    cache_dir = Path.home() / '.cache' / 'gfpgan'
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / filename

    if model_path.exists() and not _looks_like_bad_download(model_path):
        return str(model_path)

    # Try to download from candidates
    last_err: Optional[Exception] = None
    for url in candidate_urls:
        try:
            eprint(f'Downloading GFPGAN weights from: {url}')
            tmp_path = model_path.with_suffix('.tmp')
            with urllib.request.urlopen(url) as r, open(tmp_path, 'wb') as f:
                f.write(r.read())
            # Validate download
            tmp_ok = not _looks_like_bad_download(tmp_path)
            if not tmp_ok:
                try:
                    tmp_path.unlink(missing_ok=True)  # discard bad file
                except Exception:
                    pass
                raise RuntimeError('downloaded file is not a valid GFPGAN weights blob')
            tmp_path.replace(model_path)
            eprint(f'Downloaded model to: {model_path}')
            return str(model_path)
        except Exception as exc:
            last_err = exc
            eprint(f'Failed to download from {url}: {exc}')
            continue

    # If we reach here, no download worked
    raise RuntimeError(f'Unable to obtain GFPGAN weights: {last_err}')

def run_gfpgan(img_rgb, version: str, scale: int, weight: float, bg_upsampler_name: Optional[str], device: str, emphasize_face: bool, bg_model: Optional[str], bg_tile: Optional[int]):
    from gfpgan import GFPGANer
    import os
    
    eprint(f"Initializing GFPGAN with device: {device}, scale: {scale}, weight: {weight}")
    
    t_model0 = time.perf_counter()
    upsampler = build_bg_upsampler(bg_upsampler_name, device, bg_model, bg_tile)
    
    # Ensure we have a concrete model path
    try:
        model_path = ensure_gfpgan_model(version)
    except Exception as exc:
        eprint(f'Error ensuring GFPGAN model: {exc}')
        raise
    
    try:
        eprint(f"Using model path: {model_path}")
        restorer = GFPGANer(
            model_path=model_path,
            upscale=scale if scale and scale > 0 else 1,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=upsampler,
            device=device,
        )
        eprint("GFPGANer initialized successfully")
    except Exception as exc:
        eprint(f"GFPGANer initialization failed: {exc}")
        # Try a different approach - minimal initialization
        try:
            eprint("Trying minimal GFPGANer initialization...")
            restorer = GFPGANer(
                upscale=scale if scale and scale > 0 else 1,
                device=device,
            )
            eprint("Minimal GFPGANer initialized successfully")
        except Exception as exc2:
            eprint(f"Minimal initialization also failed: {exc2}")
            raise exc  # Raise original error
    finally:
        t_model1 = time.perf_counter()
        eprint(f"METRICS model_init_ms={(t_model1 - t_model0) * 1000:.2f}")
    
    try:
        # enhance returns: cropped_faces, restored_faces, restored_img
        eprint("Starting image enhancement...")
        t_enh0 = time.perf_counter()
        cpu0 = time.process_time()
        in_h, in_w = int(img_rgb.shape[0]), int(img_rgb.shape[1])
        cropped_faces, restored_faces, restored_img = restorer.enhance(
            img_rgb,
            has_aligned=False,
            only_center_face=bool(emphasize_face),
            paste_back=True,
            weight=weight if weight else 0.9
        )
        eprint("Image enhancement completed")
        
        if restored_img is None:
            raise ValueError("GFPGAN returned None for restored image")
        out_h, out_w = int(restored_img.shape[0]), int(restored_img.shape[1])
        eprint(f"METRICS input_w={in_w} input_h={in_h} output_w={out_w} output_h={out_h}")
        t_enh1 = time.perf_counter()
        cpu1 = time.process_time()
        eprint(f"METRICS enhance_ms={(t_enh1 - t_enh0) * 1000:.2f} cpu_ms={(cpu1 - cpu0) * 1000:.2f}")
            
        return restored_img
    except Exception as exc:
        eprint(f"GFPGAN enhance failed: {exc}")
        raise

def save_png_rgb(img_rgb, out_path: str):
    import cv2
    import numpy as np
    if img_rgb is None:
        raise ValueError('no image to save')
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(out_path, img_bgr)
    if not ok:
        raise RuntimeError('failed to write output image')

def main():
    args = parse_args()
    t0 = time.perf_counter()
    cpu_start = time.process_time()
    try:
        with open(args.json, 'r', encoding='utf-8') as f:
            payload = json.load(f)
    except Exception as exc:
        eprint(f'failed to read json: {exc}')
        sys.exit(2)

    input_obj = (payload or {}).get('input') or {}
    img_data_url = input_obj.get('img')
    if not is_data_url(img_data_url):
        eprint('input.img must be a data URL with base64 payload')
        sys.exit(3)

    try:
        t_decode0 = time.perf_counter()
        raw_bytes, _mime = decode_data_url(img_data_url)
        img_rgb = load_image(raw_bytes)
        eprint(f"Loaded image with shape: {img_rgb.shape}, dtype: {img_rgb.dtype}")
        
        # Validate image format
        if len(img_rgb.shape) != 3 or img_rgb.shape[2] != 3:
            raise ValueError(f"Expected RGB image with 3 channels, got shape: {img_rgb.shape}")
            
        if img_rgb.dtype != 'uint8':
            eprint(f"Converting image from {img_rgb.dtype} to uint8")
            img_rgb = img_rgb.astype('uint8')
        t_decode1 = time.perf_counter()
        eprint(f"METRICS decode_ms={(t_decode1 - t_decode0) * 1000:.2f}")
            
    except Exception as exc:
        eprint(f'decode error: {exc}')
        sys.exit(4)

    version = input_obj.get('version') or 'GFPGANv1.4'
    scale = int(input_obj.get('scale') or 1)
    weight = float(input_obj.get('weight') or 0.9)
    bg_upsampler = input_obj.get('bg_upsampler') or 'none'
    denoise_strength = float(input_obj.get('denoise_strength') or 0.0)
    emphasize_face = bool(input_obj.get('emphasize_face') or False)
    restore_old_photo = bool(input_obj.get('restore_old_photo') or False)
    color_correction = bool(input_obj.get('color_correction') or False)
    sharpen_strength = float(input_obj.get('sharpen_strength') or 0.0)
    bg_model = input_obj.get('bg_model') or 'realesr-general-x4v3'
    bg_tile = int(input_obj.get('bg_tile') or 0)

    device = select_device()

    # Optional denoise pre-pass for restoring old noisy images
    if restore_old_photo and denoise_strength > 0:
        try:
            import cv2
            h = max(3, min(15, int(denoise_strength * 15)))
            img_rgb = cv2.fastNlMeansDenoisingColored(img_rgb, None, h, h, 7, 21)
            eprint(f"Applied denoise pre-pass with strength {h}")
        except Exception as exc:
            eprint(f"Pre-denoise failed, continuing without it: {exc}")
    try:
        restored = run_gfpgan(img_rgb, version, scale, weight, bg_upsampler, device, emphasize_face, bg_model, bg_tile)
    except Exception as exc:
        eprint(f'GFPGAN failed: {exc}')
        sys.exit(5)

    os.makedirs(args.out, exist_ok=True)
    out_name = f"{args.job}.png"
    out_path = os.path.join(args.out, out_name)
    # Optional post-process: color correction and sharpening
    try:
        import cv2
        import numpy as np
        out_img = restored
        if color_correction:
            try:
                lab = cv2.cvtColor(out_img, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                cl = clahe.apply(l)
                lab = cv2.merge((cl, a, b))
                out_img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                eprint('Applied CLAHE color correction')
            except Exception as exc:
                eprint(f'Color correction failed: {exc}')
        if sharpen_strength and sharpen_strength > 0:
            s = max(0.1, min(2.0, float(sharpen_strength)))
            blurred = cv2.GaussianBlur(out_img, (0,0), sigmaX=1.0)
            out_img = cv2.addWeighted(out_img, 1 + s, blurred, -s, 0)
            eprint(f'Applied unsharp mask with strength {s}')
        t_save0 = time.perf_counter()
        save_png_rgb(out_img, out_path)
        t_save1 = time.perf_counter()
        eprint(f"METRICS save_ms={(t_save1 - t_save0) * 1000:.2f}")
    except Exception as exc:
        eprint(f'failed to save output: {exc}')
        sys.exit(6)

    # Success: print only the filename, per contract
    print(out_name)
    # Final process metrics
    t1 = time.perf_counter()
    cpu_end = time.process_time()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # ru_maxrss: kilobytes on Linux, bytes on macOS; normalize to MB best-effort
    ru = usage.ru_maxrss
    if ru > 10_000_000:  # looks like bytes
        maxrss_mb = ru / (1024 * 1024)
    else:  # assume kilobytes
        maxrss_mb = ru / 1024
    eprint(f"METRICS py_wall_ms={(t1 - t0) * 1000:.2f} py_cpu_ms={(cpu_end - cpu_start) * 1000:.2f} py_maxrss_mb={maxrss_mb:.1f}")

if __name__ == '__main__':
    main()


