import sys

_OTHER_COMMANDS = {"pick", "render", "check", "serve", "-h", "--help"}

if not _OTHER_COMMANDS & set(sys.argv[1:]):  # the desktop app: show something before the slow imports
    from .gui import splash

    if not splash.start():
        sys.exit(0)  # already starting from an earlier click

    def _heavy():
        import torch  # noqa: F401  (load PyTorch's CUDA DLLs before onnxruntime)

        from . import cli, pipeline  # noqa: F401  (cv2, numpy, ...)

    splash.load("Loading components…", _heavy)
    splash.status("Opening the window…")

import torch  # noqa: F401  (load PyTorch's CUDA DLLs before onnxruntime)

from .cli import main

sys.exit(main())
