import argparse
import os
import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager


ROOT = Path(__file__).resolve().parent


def execute(profile, run_name):
    notebook_path = ROOT / "Study_0B.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    environment = {**os.environ, "STUDY0B_PROFILE": profile, "STUDY0B_RUN": run_name}
    manager.start_kernel(cwd=str(ROOT), env=environment)
    client = manager.blocking_client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=120)
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type != "code":
                continue
            cell.outputs = []
            cell.execution_count = None
            message_id = client.execute(cell.source, stop_on_error=True)
            while True:
                message = client.get_iopub_msg(timeout=1200)
                if message.get("parent_header", {}).get("msg_id") != message_id:
                    continue
                kind, content = message["msg_type"], message["content"]
                if kind == "status" and content["execution_state"] == "idle":
                    break
                if kind == "execute_input":
                    cell.execution_count = content["execution_count"]
                elif kind == "stream":
                    cell.outputs.append(nbformat.v4.new_output("stream", name=content["name"], text=content["text"]))
                elif kind in ("display_data", "execute_result"):
                    output = {"data": content["data"], "metadata": content["metadata"]}
                    if kind == "execute_result":
                        output["execution_count"] = content["execution_count"]
                    cell.outputs.append(nbformat.v4.new_output(kind, **output))
                elif kind == "error":
                    raise RuntimeError(f"Notebook cell {index} failed: {content['ename']}: {content['evalue']}")
            print(f"Executed cell {index}", flush=True)
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    notebook.metadata["kernelspec"] = {"display_name":"Python 3", "language":"python", "name":"python3"}
    nbformat.validate(notebook)
    output = ROOT / "runs" / run_name / "smoke_notebook.ipynb" if profile == "smoke" else notebook_path
    nbformat.write(notebook, output)
    print(f"Clean-kernel {profile} execution passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["smoke", "full", "public"])
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    execute(args.profile, args.run)
