"""Serve a localhost-only browser preview and real INT8 inference over UCI samples."""
import argparse
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
import numpy as np
import tensorflow as tf
from .augmentation import rotate_z
from .data_loader import LABELS, load_dataset

ROOT = Path(__file__).resolve().parents[1]
class State:
    def __init__(self, data, artifacts):
        self.dataset = load_dataset(data)
        self.config = json.loads((artifacts / "preprocessing_config.json").read_text())
        export = json.loads((artifacts / "export_report.json").read_text())
        self.subject = export["test_subject"]
        self.interpreter = tf.lite.Interpreter(model_path=str(artifacts / "har_model_int8.tflite"), num_threads=1)
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]
        if self.inp["dtype"] != np.int8 or self.out["dtype"] != np.int8:
            raise RuntimeError("Expected an INT8 model")

    def sample(self, activity, sample_index, angle):
        if activity not in LABELS or sample_index < 0 or angle not in (0,15,30,45,90,180):
            raise ValueError("Invalid sample selection")
        candidates = np.flatnonzero((self.dataset.subjects == self.subject) & (self.dataset.y == LABELS.index(activity)))
        if not len(candidates): raise ValueError("Activity unavailable for this subject")
        dataset_index = int(candidates[sample_index % len(candidates)])
        raw = rotate_z(self.dataset.x[dataset_index:dataset_index+1], angle)
        standardized = (raw - np.asarray(self.config["mean"], dtype=np.float32)) / np.asarray(self.config["scale"], dtype=np.float32)
        scale, zero = self.inp["quantization"]
        value = np.clip(np.rint(standardized / scale + zero), -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.inp["index"], value)
        start = perf_counter(); self.interpreter.invoke(); elapsed = (perf_counter() - start) * 1000
        scores = self.interpreter.get_tensor(self.out["index"])[0]
        out_scale, out_zero = self.out["quantization"]
        scores = (scores.astype(np.float32) - out_zero) * out_scale
        return {"subject": self.subject, "reference": activity, "prediction": LABELS[int(np.argmax(scores))], "scores": dict(zip(LABELS, map(float, scores))), "angle": angle, "sample_number": sample_index % len(candidates) + 1, "sample_count": len(candidates), "latency_ms": elapsed, "accelerometer": raw[0,::2,:3].tolist()}

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, state, directory, **kwargs):
        self.state = state
        super().__init__(*args, directory=str(directory), **kwargs)
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/api/sample":
            try:
                query = parse_qs(url.query)
                payload = self.state.sample(query.get("activity", [LABELS[0]])[0], int(query.get("index", ["0"])[0]), int(query.get("angle", ["0"])[0]))
                content = json.dumps(payload).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(content))); self.end_headers(); self.wfile.write(content)
            except (ValueError, IndexError) as error:
                self.send_error(400, str(error))
            return
        return super().do_GET()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT.parent / "UCI HAR Dataset")
    p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/export_rotation_sujet1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--web", type=Path, default=ROOT / "flutter_app/build/web")
    args=p.parse_args()
    if not (args.web / "index.html").exists(): p.error("Build web absent : exécuter flutter build web d’abord")
    state=State(args.data, args.artifacts)
    server=HTTPServer(("127.0.0.1", args.port), partial(Handler, state=state, directory=args.web))
    print(f"Aperçu local : http://127.0.0.1:{server.server_port}/", flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
if __name__ == "__main__": main()
