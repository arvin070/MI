#!/usr/bin/env python3
"""PHASE 13-14 - export a checkpoint to ONNX and benchmark on-device cost.

    python scripts/export_onnx.py --run checkpoints/A7_full --benchmark

Exports at batch size 1 with a fixed window, which is how the model runs on a
phone, then verifies the ONNX output against PyTorch and measures latency,
model size and peak memory.  FP16 and dynamic INT8 variants are produced and
checked for accuracy loss so the deployment trade-off is measured rather than
assumed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.blocks import count_params  # noqa: E402


class ExportWrapper(torch.nn.Module):
    """Flattens :class:`ModelOutput` into a fixed tuple of tensors.

    ONNX has no notion of the dataclass the model returns, and a stable output
    order is what the on-device consumer binds to.  Disabled heads emit a
    zero-length placeholder so the signature never changes between variants.
    """

    OUTPUT_NAMES = ["speed_mps", "speed_sigma", "attitude_correction",
                    "motion_probabilities", "phone_reliability",
                    "alignment_confidence"]

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        o = self.model(x)
        b = x.shape[0]
        z1 = torch.zeros(b, dtype=x.dtype, device=x.device)
        speed = o.speed_mps
        sigma = o.speed_sigma if o.speed_sigma is not None else z1
        att = (o.attitude_correction if o.attitude_correction is not None
               else torch.zeros(b, 3, dtype=x.dtype, device=x.device))
        mot = (o.motion_probs if o.motion_probs is not None
               else torch.zeros(b, 1, dtype=x.dtype, device=x.device))
        rel = o.phone_reliability if o.phone_reliability is not None else z1
        ali = o.alignment_confidence if o.alignment_confidence is not None else z1
        return speed, sigma, att, mot, rel, ali


def benchmark_torch(model, x: torch.Tensor, n: int = 300, warmup: int = 50) -> dict:
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    return {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)),
            "p95_ms": float(np.percentile(ts, 95)), "min_ms": float(ts.min())}


def benchmark_onnx(path: str, x: np.ndarray, n: int = 300, warmup: int = 50,
                   threads: int = 1) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {name: x})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts)
    return {"mean_ms": float(ts.mean()), "median_ms": float(np.median(ts)),
            "p95_ms": float(np.percentile(ts, 95)), "min_ms": float(ts.min()),
            "threads": threads}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--which", default="best")
    ap.add_argument("--out", default=None)
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--n-bench", type=int, default=300)
    args = ap.parse_args()

    from scripts.evaluate import load_run

    torch.set_num_threads(1)               # phone-like single-thread inference
    model, cfg, prep, norm, spec, head_cfg = load_run(args.run, args.which)
    tag = cfg.get("tag", Path(args.run).name)
    out_dir = Path(args.out or f"results/{tag}/export")
    out_dir.mkdir(parents=True, exist_ok=True)

    from scripts.evaluate import channel_count

    # cfg["channels"] holds feature-*group* names; the channel count comes from
    # the recorded expansion, not from len() of the group list
    C = channel_count(cfg)
    W = spec.length
    wrapper = ExportWrapper(model).eval()
    x = torch.randn(1, C, W)

    report: dict = {"tag": tag, "arch": cfg["arch"], "channels": C, "window": W,
                    "window_s": spec.seconds, "n_params": count_params(model),
                    "param_bytes_fp32": count_params(model) * 4}

    # ---- FP32 export ------------------------------------------------------
    # The dynamo exporter in torch 2.x mishandles the legacy ``dynamic_axes``
    # spelling for this graph, so the legacy tracer is tried first and a
    # fixed-batch export is the fallback.  Batch 1 is the deployment case
    # anyway; a dynamic batch axis only makes bulk evaluation convenient.
    fp32 = out_dir / f"{tag}_fp32.onnx"
    dyn_axes = {"imu_window": {0: "batch"},
                **{n: {0: "batch"} for n in ExportWrapper.OUTPUT_NAMES}}
    export_mode = None
    for kwargs, mode in (
        (dict(dynamo=False, dynamic_axes=dyn_axes), "legacy-dynamic"),
        (dict(dynamic_shapes={"x": {0: torch.export.Dim("batch")}}), "dynamo-dynamic"),
        (dict(dynamo=False), "legacy-fixed-batch1"),
        ({}, "dynamo-fixed-batch1"),
    ):
        try:
            torch.onnx.export(
                wrapper, (x,), str(fp32), opset_version=args.opset,
                input_names=["imu_window"], output_names=ExportWrapper.OUTPUT_NAMES,
                do_constant_folding=True, **kwargs)
            export_mode = mode
            break
        except Exception as exc:
            last_err = exc
    if export_mode is None:
        raise RuntimeError(f"ONNX export failed in every mode: {last_err}")
    report["export_mode"] = export_mode
    report["dynamic_batch"] = "dynamic" in export_mode
    report["fp32_path"] = str(fp32)
    report["fp32_size_mb"] = fp32.stat().st_size / 1e6

    # ---- parity against PyTorch -------------------------------------------
    import onnxruntime as ort

    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    nb = 8 if report["dynamic_batch"] else 1
    xt = torch.randn(nb, C, W)
    with torch.no_grad():
        ref = wrapper(xt)
    got = sess.run(None, {"imu_window": xt.numpy()})
    parity = {n: float(np.abs(r.numpy() - g).max())
              for n, r, g in zip(ExportWrapper.OUTPUT_NAMES, ref, got)}
    report["onnx_vs_torch_max_abs_diff"] = parity
    report["parity_ok"] = bool(max(parity.values()) < 1e-4)
    print(f"[export] {tag}: FP32 {report['fp32_size_mb']:.3f} MB via {export_mode}  "
          f"parity max diff {max(parity.values()):.2e} "
          f"({'OK' if report['parity_ok'] else 'MISMATCH'})")

    # ---- FP16 -------------------------------------------------------------
    try:
        from onnxconverter_common import float16 as f16
        import onnx

        m16 = f16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True)
        fp16 = out_dir / f"{tag}_fp16.onnx"
        onnx.save(m16, str(fp16))
        s16 = ort.InferenceSession(str(fp16), providers=["CPUExecutionProvider"])
        g16 = s16.run(None, {"imu_window": xt.numpy()})
        report["fp16_size_mb"] = fp16.stat().st_size / 1e6
        report["fp16_max_abs_diff"] = {n: float(np.abs(r.numpy() - g).max())
                                       for n, r, g in zip(ExportWrapper.OUTPUT_NAMES,
                                                          ref, g16)}
        report["fp16_path"] = str(fp16)
        print(f"[export] FP16 {report['fp16_size_mb']:.3f} MB  "
              f"speed diff {report['fp16_max_abs_diff']['speed_mps']:.2e} m/s")
    except Exception as exc:
        report["fp16_error"] = str(exc)
        print(f"[export] FP16 skipped: {exc}")

    # ---- INT8 -------------------------------------------------------------
    # ONNX Runtime's dynamic quantiser cannot handle this graph on the installed
    # toolchain: the exported Gemm for a Linear with one output feature carries a
    # transposed weight-shape annotation, and quantisation inherits it.  Both the
    # legacy and dynamo exporters, opsets 13/14/17, `quant_pre_process` and
    # restricting `op_types_to_quantize` all fail the same way, so the exact
    # error is recorded rather than papered over.  The INT8 question itself is
    # still answered, using PyTorch dynamic quantisation of the Linear and GRU
    # layers -- which is where nearly all the weights are.
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        fixed = out_dir / f"{tag}_fp32_bs1.onnx"
        for kwargs in (dict(dynamo=False), {}):
            try:
                torch.onnx.export(wrapper, (x,), str(fixed), opset_version=args.opset,
                                  input_names=["imu_window"],
                                  output_names=ExportWrapper.OUTPUT_NAMES,
                                  do_constant_folding=True, **kwargs)
                break
            except Exception:
                continue
        report["fp32_bs1_path"] = str(fixed)
        int8 = out_dir / f"{tag}_int8.onnx"
        quantize_dynamic(str(fixed), str(int8), weight_type=QuantType.QInt8)
        s8 = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
        x1 = torch.randn(1, C, W)
        with torch.no_grad():
            ref1 = wrapper(x1)
        g8 = s8.run(None, {"imu_window": x1.numpy()})
        report["int8_size_mb"] = int8.stat().st_size / 1e6
        report["int8_max_abs_diff"] = {n: float(np.abs(r.numpy() - g).max())
                                       for n, r, g in zip(ExportWrapper.OUTPUT_NAMES,
                                                          ref1, g8)}
        report["int8_path"] = str(int8)
        print(f"[export] ONNX INT8 {report['int8_size_mb']:.3f} MB  "
              f"speed diff {report['int8_max_abs_diff']['speed_mps']:.2e} m/s")
    except Exception as exc:
        report["onnx_int8_error"] = str(exc)[:300]
        print(f"[export] ONNX INT8 unavailable on this toolchain: {str(exc)[:110]}")

    # PyTorch dynamic INT8 as the substantive answer
    try:
        import copy
        import torch.ao.quantization as tq

        qm = tq.quantize_dynamic(copy.deepcopy(wrapper).eval(),
                                 {torch.nn.Linear, torch.nn.GRU},
                                 dtype=torch.qint8)
        x1 = torch.randn(64, C, W)
        with torch.no_grad():
            ref1 = wrapper(x1)
            got1 = qm(x1)
        import io as _io

        buf32, buf8 = _io.BytesIO(), _io.BytesIO()
        torch.save(wrapper.state_dict(), buf32)
        torch.save(qm.state_dict(), buf8)
        report["torch_int8_size_mb"] = buf8.tell() / 1e6
        report["torch_fp32_state_mb"] = buf32.tell() / 1e6
        report["torch_int8_max_abs_diff"] = {
            n: float((r - g).abs().max()) for n, r, g in
            zip(ExportWrapper.OUTPUT_NAMES, ref1, got1)}
        report["torch_int8_speed_rmse_delta"] = float(
            ((ref1[0] - got1[0]) ** 2).mean().sqrt())
        report["latency_torch_int8_bs1"] = benchmark_torch(qm, x, max(50, args.n_bench // 3))
        print(f"[export] PyTorch INT8 {report['torch_int8_size_mb']:.3f} MB "
              f"(FP32 state {report['torch_fp32_state_mb']:.3f} MB)  "
              f"speed RMSE delta {report['torch_int8_speed_rmse_delta']:.4f} m/s  "
              f"median {report['latency_torch_int8_bs1']['median_ms']:.3f} ms")
    except Exception as exc:
        report["torch_int8_error"] = str(exc)[:300]
        print(f"[export] PyTorch INT8 skipped: {str(exc)[:110]}")

    # ---- latency and memory ----------------------------------------------
    if args.benchmark:
        import resource

        report["latency_torch_bs1"] = benchmark_torch(wrapper, x, args.n_bench)
        report["latency_onnx_fp32_1thread"] = benchmark_onnx(
            str(fp32), x.numpy(), args.n_bench, threads=1)
        report["latency_onnx_fp32_4thread"] = benchmark_onnx(
            str(fp32), x.numpy(), args.n_bench, threads=4)
        for key, path_key in (("latency_onnx_fp16_1thread", "fp16_path"),
                              ("latency_onnx_int8_1thread", "int8_path")):
            # int8_path is absent when ONNX quantisation was unavailable
            if path_key in report:
                try:
                    report[key] = benchmark_onnx(report[path_key], x.numpy(),
                                                 args.n_bench, threads=1)
                except Exception as exc:
                    report[key] = {"error": str(exc)}
        report["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        # a streaming deployment holds one window of input plus the weights
        report["input_buffer_kb"] = C * W * 4 / 1024
        lat = report["latency_onnx_fp32_1thread"]
        print(f"[export] latency (ONNX, 1 thread, batch 1): "
              f"median {lat['median_ms']:.3f} ms  p95 {lat['p95_ms']:.3f} ms")
        print(f"[export] real-time factor at 10 Hz: "
              f"{lat['median_ms'] / 100.0 * 100:.2f}% of the sample budget")

    with open(out_dir / "export_report.json", "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"[export] wrote {out_dir}/export_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
