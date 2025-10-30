# Minimal torchvision shim for GFPGAN/basicsr imports on macOS arm64
# Provides torchvision.transforms.functional_tensor.rgb_to_grayscale if missing.
try:
    import types
    import sys
    import importlib
    # Try to import the module
    try:
        mod = importlib.import_module('torchvision.transforms.functional_tensor')
    except ImportError:
        # Module doesn't exist, create it
        import torchvision.transforms as tv_transforms
        mod = types.ModuleType('functional_tensor')
        sys.modules['torchvision.transforms.functional_tensor'] = mod
        tv_transforms.functional_tensor = mod
    
    # Add rgb_to_grayscale if missing
    if not hasattr(mod, 'rgb_to_grayscale'):
        def rgb_to_grayscale(img):
            # img: tensor-like HxWxC or CxHxW; try to handle both formats
            import torch
            if not isinstance(img, torch.Tensor):
                img = torch.as_tensor(img)
            try:
                # Try channel dim -3 (CxHxW) or -1 (HxWxC)
                if img.ndim == 3:
                    if img.shape[-1] == 3 or img.shape[-1] == 1:
                        # HxWxC format
                        return img.mean(dim=-1, keepdim=True)
                    else:
                        # CxHxW format
                        return img.mean(dim=0, keepdim=True)
                return img.mean(dim=-3, keepdim=True)
            except Exception:
                return img
        mod.rgb_to_grayscale = rgb_to_grayscale
except Exception as exc:
    # best-effort shim; safe to ignore if torchvision not present yet
    import sys
    sys.stderr.write(f'sitecustomize shim warning: {exc}\n')
    pass


