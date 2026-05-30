import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def parse_bit_config(bit_config: str):
    out = {}
    for tok in bit_config.split("_"):
        m = re.fullmatch(r"([A-Za-z]+)(\d+)", tok)
        if m:
            out[m.group(1).lower() + "_bit"] = int(m.group(2))
    return out


def build_cfg_text(per_module_bits: dict) -> str:
    return (
        "import importlib.util\n"
        "import os\n\n"
        "_base = os.path.join(os.path.dirname(__file__), '..', '4bit.py')\n"
        "_spec = importlib.util.spec_from_file_location('base4bit', _base)\n"
        "_mod = importlib.util.module_from_spec(_spec)\n"
        "_spec.loader.exec_module(_mod)\n\n"
        "class Config(_mod.Config):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        f"        self.per_module_bits = {json.dumps(per_module_bits, ensure_ascii=False, indent=8)}\n"
    )


def parse_output_log(log_path: str):
    if not log_path or not os.path.exists(log_path):
        return None, None
    text = Path(log_path).read_text(encoding="utf-8", errors="ignore")
    accs = re.findall(r"\\* Prec@1\\s+([0-9.]+)", text)
    times = re.findall(r"\\* Prec@1 .* Time ([0-9.]+)", text)
    real_top1 = float(accs[-1]) if accs else None
    val_time_s = float(times[-1]) if times else None
    return real_top1, val_time_s


def latest_checkpoint(run_dir: str):
    if not run_dir or not os.path.isdir(run_dir):
        return "", None
    ckpts = sorted(Path(run_dir).glob("*.pth"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        return "", None
    ckpt = ckpts[-1]
    size_mb = ckpt.stat().st_size / 1024.0 / 1024.0
    return str(ckpt), round(size_mb, 4)


def detect_new_run_dir(before_dirs):
    after_dirs = set(glob.glob("./checkpoints/quant_result/*"))
    new_dirs = sorted(list(after_dirs - before_dirs), key=os.path.getmtime)
    if new_dirs:
        return new_dirs[-1]
    all_dirs = sorted(glob.glob("./checkpoints/quant_result/*"), key=os.path.getmtime)
    return all_dirs[-1] if all_dirs else ""


def main():
    parser = argparse.ArgumentParser("Run all ND solutions through ttt.py and export report")
    parser.add_argument("--cluster-json", type=str, required=True)
    parser.add_argument("--config-out-dir", type=str, default="./configs/nd_solutions")
    parser.add_argument("--ttt-script", type=str, default="./ttt.py")
    parser.add_argument("--device", type=str, default="cuda:2")
    parser.add_argument("--calib-size", type=int, default=32)
    parser.add_argument("--calib-batch-size", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-solutions", type=int, default=0, help="0 means all")
    parser.add_argument("--sleep-sec", type=float, default=1.0)
    parser.add_argument("--report-json", type=str, default="./checkpoints/mixed_precision/nd_eval_report.json")
    parser.add_argument("--report-csv", type=str, default="./checkpoints/mixed_precision/nd_eval_report.csv")
    args = parser.parse_args()

    with open(args.cluster_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    solutions = data.get("solutions", [])
    if not solutions:
        raise RuntimeError("No solutions found in cluster json.")

    if args.max_solutions > 0:
        solutions = solutions[:args.max_solutions]

    os.makedirs(args.config_out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.report_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.report_csv), exist_ok=True)

    rows = []

    for i, sol in enumerate(solutions):
        alloc = sol.get("allocation", {})
        per_module_bits = {mname: parse_bit_config(info.get("bit_config", "")) for mname, info in alloc.items()}

        cfg_path = os.path.join(args.config_out_dir, f"nd_{i:03d}.py")
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(build_cfg_text(per_module_bits))

        obj = sol.get("objectives", {})
        print(f"[{i:03d}] proxy_latency={obj.get('latency')} proxy_size={obj.get('model_size')} pred_acc={obj.get('accuracy')}")

        before_dirs = set(glob.glob("./checkpoints/quant_result/*"))

        cmd = [
            sys.executable, args.ttt_script,
            "--config", cfg_path,
            "--device", args.device,
            "--calib-size", str(args.calib_size),
            "--calib-batch-size", str(args.calib_batch_size),
            "--val-batch-size", str(args.val_batch_size),
            "--num-workers", str(args.num_workers),
        ]
        print("RUN:", " ".join(cmd))
        ret = subprocess.run(cmd)

        run_dir = detect_new_run_dir(before_dirs)
        log_path = os.path.join(run_dir, "output.log") if run_dir else ""
        real_top1, val_time_s = parse_output_log(log_path)
        ckpt_path, ckpt_size_mb = latest_checkpoint(run_dir)

        rows.append({
            "solution_id": i,
            "config_path": cfg_path,
            "run_dir": run_dir,
            "return_code": ret.returncode,
            "proxy_latency": obj.get("latency"),
            "proxy_model_size": obj.get("model_size"),
            "predicted_acc": obj.get("accuracy"),
            "real_top1": real_top1,
            "val_time_s": val_time_s,
            "checkpoint_path": ckpt_path,
            "checkpoint_size_mb": ckpt_size_mb,
        })

        time.sleep(args.sleep_sec)

    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    with open(args.report_csv, "w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("Saved report json:", args.report_json)
    print("Saved report csv :", args.report_csv)


if __name__ == "__main__":
    main()