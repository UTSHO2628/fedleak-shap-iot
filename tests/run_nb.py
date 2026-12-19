import sys, os, time, nbformat
from nbclient import NotebookClient
nb_path, out_path = sys.argv[1], sys.argv[2]
nb = nbformat.read(nb_path, as_version=4)
t = time.time()
client = NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(out_path)}})
try:
    client.execute()
    ok = True
except Exception as e:
    ok = False; print("EXECUTION FAILED:", type(e).__name__, str(e)[-3000:])
nbformat.write(nb, out_path)
print(f"{'OK' if ok else 'FAILED'} in {time.time() - t:.0f}s ->", out_path)
