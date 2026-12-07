# Name That LLM - solution-b submission (offline). Copies the code dataset into the working folder
# and runs submit.py with the attached Open Pool. Output: /kaggle/working/submission.parquet
import shutil, subprocess, sys
from pathlib import Path

inp = Path("/kaggle/input")
code_dir = next(p.parent for p in inp.rglob("submit.py"))
pool = next(inp.rglob("ntl_open_pool.parquet"))
print("code:", code_dir, "| pool:", pool, flush=True)

work = Path("/kaggle/working")
for f in ["common.py", "openpool.py", "submit.py"]:
    shutil.copy(code_dir / f, work / f)
(work / "results").mkdir(exist_ok=True)
shutil.copy(code_dir / "summary.json", work / "results" / "summary.json")

subprocess.run([sys.executable, "-u", "submit.py", "--open-pool", str(pool)], cwd=work, check=True)
for f in ["common.py", "openpool.py", "submit.py"]:
    (work / f).unlink()
shutil.rmtree(work / "results", ignore_errors=True)
print("done:", list(work.iterdir()), flush=True)
