"""Authorized-data runner for the paper's ten PC-HMM holdout splits."""
import argparse
from pathlib import Path
import json
from AEC_ST_HHMM.real_data import freeze_peter_formal_protocol as protocol
from AEC_ST_HHMM.real_data import run_peter_original_apc_only as engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="Local root of authorized workbooks")
    parser.add_argument("--output",type=Path,default=Path("private/formal"))
    parser.add_argument("--fit",action="store_true",help="Run the expensive PC-HMM fits after creating masks")
    parser.add_argument("--split",type=int,choices=range(1,11),help="Restrict fitting to a single split")
    args=parser.parse_args()
    if args.split and not args.fit:
        parser.error("--split applies to --fit")
    if not (args.output/"formal_protocol_manifest.json").is_file():
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError("Use a new empty directory for private results")
        cmd=["--data-dir",str(args.data),"--output-dir",str(args.output)]
        protocol.run(protocol.build_parser().parse_args(cmd))
    else:
        manifest=json.loads((args.output/"formal_protocol_manifest.json").read_text())
        for book in ["fixations-new.xlsx","stimuli-info.xlsx"]:
            p=(args.data/book).resolve()
            if manifest["source_hashes"].get(str(p))!=protocol._sha256(p):
                raise ValueError("Data path or file changed. Use a fresh output directory.")
    manifest=json.loads((args.output/"formal_protocol_manifest.json").read_text())
    if manifest["protocol_id"]!=protocol.PROTOCOL_ID or len(manifest["mask_entries"])!=10:
        raise ValueError("Unexpected holdout design")
    for i,entry in enumerate(manifest["mask_entries"],1):
        path=args.output/"masks"/f"mask_{i:02d}.npz"
        if entry["sha256"]!=protocol._sha256(path) or entry["fit_seed"]!=protocol.FIT_SEEDS[i-1]:
            raise ValueError("Mask or fit seed changed")
    print("Ten holdout masks ready. Keep the entire output directory private.")
    if args.fit:
        for i,seed in enumerate(protocol.FIT_SEEDS,1):
            if args.split and args.split!=i:
                continue
            path=args.output/"apc"/f"rep_{i:02d}"
            if path.exists():
                raise FileExistsError(path)
            mask=args.output/"masks"/f"mask_{i:02d}.npz"
            cmd=["--data-dir",str(args.data),"--mask-file",str(mask),
                 "--output-dir",str(path),"--fit-seed",str(seed)]
            if i==1:
                cmd.append("--save-parents")
            engine.run(engine.build_parser().parse_args(cmd))
