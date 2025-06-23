from pathlib import Path
import os
import subprocess

DATA_DIR = Path(__file__).parent / "data"
need_files = ["graph.json", "my_precomputed_embeddings.pkl"]

def ensure_data():
    if os.environ.get("TOT_SKIP_DOWNLOAD"):
        return
    missing = [f for f in need_files if not (DATA_DIR / f).exists()]
    if missing:
        print("\u261D\uFE0F  数据缺失：", missing, "开始自动下载 ...")
        script = Path(__file__).parent.parent / "scripts" / "get_data.sh"
        subprocess.check_call(["bash", str(script)])
        print("\u2705 数据已就绪！\n")

ensure_data()
