"""Serve the MOT17 index on loopback only."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qsl, urlsplit

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from build_index import INDEX, unit
from clip_features import text_feats
from eval_text_search import Adapter
from personsearch.search.index import rank


class Search:
    def __init__(self):
        with np.load(INDEX) as data:
            self.records = json.loads(str(data["records"]))
            self.images = data["images"]
            self.clip = data["clip"]
            self.reid = data["reid"]
            name = str(data["model"])
        self.features = {"zero-shot": self.clip}
        weights = INDEX.parent / "clip" / name.replace("/", "__") / "adapter.pt"
        if weights.exists():
            adapter = Adapter(self.clip.shape[1])
            adapter.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            with torch.inference_mode():
                self.features["adapter"] = adapter.eval()(torch.from_numpy(self.clip)).numpy()
        self.model = AutoModel.from_pretrained(name).eval()
        self.proc = AutoProcessor.from_pretrained(name)

    def search(self, q="", ref="", camera="", zone="", start="", end="", method="zero-shot"):
        t = perf_counter()
        exclude = None
        if ref:
            exclude = int(ref)
            if not 0 <= exclude < len(self.records):
                raise ValueError("Unknown track.")
            scores = self.reid @ self.reid[exclude]
        elif q.strip():
            if method not in self.features:
                raise ValueError("Text model unavailable. Run M4 evaluation first.")
            if len(q) > 300:
                raise ValueError("Use a shorter description.")
            vector = text_feats(self.model, self.proc, [q.strip()], torch.device("cpu"), False)
            scores = self.features[method] @ unit(vector.astype("f"))[0]
        else:
            scores = np.zeros(len(self.records))
        rows = rank(self.records, scores, camera, zone, float(start or 0), float(end) if end else None, exclude)
        return dict(results=rows, ms=round((perf_counter() - t) * 1000, 2))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        engine = self.server.engine
        if url.path == "/":
            return self.reply("text/html", Path(__file__).with_name("search.html").read_bytes())
        if url.path == "/methods":
            return self.reply("application/json", json.dumps(list(engine.features)).encode())
        if url.path == "/cameras":
            return self.reply("application/json", json.dumps(sorted({r["camera"] for r in engine.records})).encode())
        if url.path == "/search":
            params = dict(parse_qsl(url.query))
            if params.keys() - {"q", "ref", "camera", "zone", "start", "end", "method"}:
                return self.send_error(400)
            try:
                data = engine.search(**params)
            except ValueError as exc:
                return self.reply("text/plain", str(exc).encode(), 400)
            return self.reply("application/json", json.dumps(data).encode())
        if url.path.startswith("/crop/"):
            key = url.path[6:]
            if key.isdecimal() and len(key) < 10 and int(key) < len(engine.images):
                return self.reply("image/jpeg", bytes(engine.images[int(key)]))
        self.send_error(404)

    def reply(self, mime, data, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass  # Don't log descriptions.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if not INDEX.exists():
        parser.error("Run python scripts/build_index.py first.")
    engine = Search()
    if args.benchmark:
        print(len(engine.records), "tracks")
        searches = [dict(q="a person wearing a red jacket", method=m) for m in engine.features]
        for params in searches + [dict(ref="0")]:
            engine.search(**params)
            times = [engine.search(**params)["ms"] for _ in range(30)]
            print(params, "median, p95 ms", np.percentile(times, [50, 95]))
        return
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = engine
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
