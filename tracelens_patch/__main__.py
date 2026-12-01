###############################################################################
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
import sys

if __package__ in (None, ""):
    # Run as ``python3 <checkout>/tracelens_patch``: make the package importable
    # without installing it.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracelens_patch.cli import main  # noqa: E402

sys.exit(main())
