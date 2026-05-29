"""pytest kök konfigürasyonu.

Bu repo bir paket olarak kurulmaz (pyproject: tool.uv.package = false), bu yüzden
test'lerin `eval` paketini import edebilmesi için repo kökünü sys.path'e ekliyoruz.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
