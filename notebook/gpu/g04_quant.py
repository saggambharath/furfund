# Stayless photo model, GPU stage 4: pick the quantisation that keeps the browser model faithful.
# Plain dynamic int8 moved predictions by ~1.8 points on average, so compare finer-grained options.
from onnxruntime.quantization.shape_inference import quant_pre_process
pre_path = f"{OUT}/photo_coach_pre.onnx"
quant_pre_process(fp32_path, pre_path, skip_symbolic_shape=True)
fs = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"]); fa, ff = fs.run(None, {"image": X})

def check(path, label):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); a, f = s.run(None, {"image": X})
    row = dict(variant=label, MB=round(os.path.getsize(path) / 1e6, 1), appeal_mean_abs=round(float(np.abs(a - fa).mean()), 2),
               appeal_max_abs=round(float(np.abs(a - fa).max()), 2), flag_max_abs=round(float(np.abs(f - ff).max()), 3),
               flag_decisions_same=round(float(np.mean([(f[:, j] >= thr[fl]) == (ff[:, j] >= thr[fl]) for j, fl in enumerate(FLAGS)])), 4))
    print(row, flush=True); return row

qrows = [check(fp32_path, "fp32 (reference)")]
for label, kw in [("int8 per-tensor", dict(weight_type=QuantType.QInt8)),
                  ("int8 per-channel, MatMul only", dict(weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])),
                  ("uint8 per-channel, MatMul only", dict(weight_type=QuantType.QUInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"]))]:
    out = f"{OUT}/q_{len(qrows)}.onnx"
    try:
        quantize_dynamic(pre_path, out, **kw); qrows.append(check(out, label))
    except Exception as ex:
        print("failed", label, repr(ex)[:200])
for bits in (8, 4):
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        q = MatMulNBitsQuantizer(onnx.load(pre_path), block_size=32, is_symmetric=True, bits=bits)
        q.process(); out = f"{OUT}/q_nbits{bits}.onnx"; q.model.save_model_to_file(out, use_external_data_format=False)
        qrows.append(check(out, f"{bits}-bit weights, blocks of 32"))
    except Exception as ex:
        print("failed nbits", bits, repr(ex)[:300])
# fp16 weights stored, fp32 compute (Cast after load) — halves the download with no accuracy change.
try:
    from onnxruntime.transformers.float16 import convert_float_to_float16
    m16 = convert_float_to_float16(onnx.load(fp32_path), keep_io_types=True, disable_shape_infer=True)
    out = f"{OUT}/q_fp16.onnx"; onnx.save(m16, out); qrows.append(check(out, "fp16"))
except Exception as ex:
    print("failed fp16", repr(ex)[:300])
qtab = pd.DataFrame(qrows); print(qtab.to_string(index=False))

print(dino_scores.to_string(index=False))
print(flag_table2.to_string(index=False))
print(f"top20 {top:.1f} vs bottom20 {bot:.1f}")
print(err.groupby("bucket").apply(lambda g: pd.Series({"n": len(g), "mae": np.abs(g.y - g.p).mean(), "pred": g.p.mean()})).round(1).to_string())
