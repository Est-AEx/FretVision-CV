
import argparse, json, logging
from fretvision.config import load_config
from fretvision.cameras.devices import scan_cameras
from fretvision.calibration.intrinsics import calibrate_camera, save_calibration
from fretvision.pipeline import run_preview

def main():
    parser = argparse.ArgumentParser(prog="fretvision")
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("devices")
    dev.add_argument("--max-index", type=int, default=10)
    for name in ("inspect", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="config/default.yaml")
    cal = sub.add_parser("calibrate")
    cal.add_argument("--camera", choices=["front", "headstock"], required=True)
    cal.add_argument("--images", required=True)
    cal.add_argument("--config", default="config/default.yaml")
    cal.add_argument("--output", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "devices":
        print(json.dumps(scan_cameras(args.max_index), indent=2))
        return
    cfg = load_config(args.config)
    if args.command == "inspect":
        print("Configuration loaded")
        print(json.dumps(scan_cameras(), indent=2))
    elif args.command == "run":
        run_preview(cfg)
    elif args.command == "calibrate":
        cc = cfg.get("calibration", {})
        result = calibrate_camera(args.images,
            (int(cc.get("board_columns", 9)), int(cc.get("board_rows", 6))),
            float(cc.get("square_size_m", .025)))
        output = args.output or f"data/calibrated/{args.camera}_intrinsics.json"
        save_calibration(result, output)
        print(f"Saved {output}; RMS={result['rms']:.4f}")

if __name__ == "__main__":
    main()
