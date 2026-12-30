"""Download Pollen Robotics' Microduck MuJoCo model into skatelab/robots/microduck/model/.

The model is not stored in this repository. Its 3D models are CC BY-NC-SA 4.0 (Pollen Robotics): non-commercial
use only, with attribution, and changes shared under the same licence. See model/LICENSE-MODELS.md after download.

    python scripts/fetch_microduck.py
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/pollen-robotics/microduck_rl.git"
COMMIT = "5cb94acc14fdaeca0e0e2b20e076b18761db0aaf"
SOURCE = "src/mjlab_microduck/robot/microduck"
XML = "robot_groundcontact.xml"
TARGET = Path(__file__).resolve().parent.parent / "skatelab" / "robots" / "microduck" / "model"


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        git("clone", "--filter=blob:none", "--no-checkout", "--quiet", REPO, tmp)
        git("sparse-checkout", "set", SOURCE, cwd=tmp)
        git("checkout", "--quiet", COMMIT, cwd=tmp)
        src = Path(tmp) / SOURCE
        xml = (src / XML).read_text()
        meshes = sorted(set(re.findall(r'file="([^"]+)"', xml)))
        if TARGET.exists():
            shutil.rmtree(TARGET)
        (TARGET / "assets").mkdir(parents=True)
        shutil.copy(src / XML, TARGET / XML)
        for name in meshes:
            shutil.copy(src / "assets" / name, TARGET / "assets" / name)
        for name in ("LICENSE", "LICENSE-MODELS.md"):
            shutil.copy(Path(tmp) / name, TARGET / name)
    print(f"Microduck {COMMIT[:8]}: {XML} and {len(meshes)} meshes -> {TARGET}")


if __name__ == "__main__":
    main()
