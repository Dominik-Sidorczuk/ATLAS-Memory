"""Standalone offline helper to export GLiNER-Relex / transformer encoder to quantized ONNX for ATLAS.

Usage (run inside an isolated temporary venv outside ATLAS pixi runtime):
    python scripts/export_relex_onnx.py \
        --model-id knowledgator/gliner-relex-base-v1.0 \
        --output-dir ~/.hermes/atlas/models/relex_onnx

ATLAS Core itself never imports torch/transformers; once `model.onnx`, `tokenizer.json`,
and `relation_prototypes.json` exist under `~/.hermes/atlas/models/relex_onnx`,
`OnnxRelexAdapter` activates automatically.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_RELATION_PROTOTYPES: Dict[str, Tuple[str, ...]] = {
    "causes": ("causes", "leads to", "powoduje", "skutkuje", "wywołuje"),
    "blocks": ("blocks", "prevents", "forbids", "blokuje", "uniemożliwia", "zabrania"),
    "requires": ("requires", "needs", "wymaga", "potrzebuje"),
    "depends_on": ("depends on", "relies on", "zależy od", "opiera się na"),
    "uses": ("uses", "utilizes", "używa", "korzysta z", "stosuje"),
    "runs_on": ("runs on", "executes on", "działa na", "uruchamiany na"),
    "part_of": ("is part of", "belongs to", "należy do", "jest częścią"),
    "replaces": ("replaces", "supersedes", "zastępuje", "unieważnia"),
    "validates": ("validates", "verifies", "weryfikuje", "sprawdza"),
    "triggers": ("triggers", "activates", "uruchamia", "aktywuje", "wyzwala"),
    "contains": ("contains", "includes", "zawiera", "obejmuje"),
    "configures": ("configures", "sets", "konfiguruje", "ustawia"),
    "limits": ("limits", "caps", "ogranicza", "limituje"),
    "connects_to": ("connects to", "feeds", "supplies", "zasila", "łączy się z"),
    "protects": ("protects", "guards", "chroni", "zabezpiecza"),
    "generates": ("generates", "produces", "generuje", "wytwarza"),
}


def _load_encoder_and_tokenizer(model_id: str, output_dir: Path):
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import load_file as load_safetensors  # noqa: PLC0415
    from transformers import AutoConfig, AutoModel, AutoTokenizer  # noqa: PLC0415

    snap_dir = Path(snapshot_download(repo_id=model_id))
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True)
    tokenizer.save_pretrained(str(output_dir))
    if not (output_dir / "tokenizer.json").is_file() and getattr(tokenizer, "backend_tokenizer", None) is not None:
        tokenizer.backend_tokenizer.save(str(output_dir / "tokenizer.json"))

    gliner_cfg_path = snap_dir / "gliner_config.json"
    if gliner_cfg_path.is_file() and not (snap_dir / "config.json").is_file():
        gliner_cfg = json.loads(gliner_cfg_path.read_text(encoding="utf-8"))
        enc_cfg = dict(gliner_cfg.get("encoder_config") or {})
        mtype = str(enc_cfg.pop("model_type", "deberta-v2"))
        cfg = AutoConfig.for_model(mtype, **enc_cfg)
        backbone = AutoModel.from_config(cfg)
        st_path = snap_dir / "model.safetensors"
        raw_sd = load_safetensors(str(st_path), device="cpu")
        prefixes = (
            "model.token_rep_layer.bert_layer.model.",
            "token_rep_layer.bert_layer.model.",
            "token_rep_layer.bert_layer.",
            "encoder.",
        )
        remapped = {}
        for k, v in raw_sd.items():
            matched_k = None
            for pfx in prefixes:
                if k.startswith(pfx):
                    matched_k = k[len(pfx) :]
                    break
            if matched_k is not None:
                remapped[matched_k] = v.float()
        if not remapped:
            raise RuntimeError(f"Could not locate encoder weights inside {st_path} (keys={list(raw_sd.keys())[:8]})")
        missing, unexpected = backbone.load_state_dict(remapped, strict=False)
        non_buf_missing = [m for m in missing if not m.endswith("position_ids")]
        if len(remapped) < 50 or len(non_buf_missing) > 4:
            raise RuntimeError(f"Encoder weight mismatch: loaded={len(remapped)}, missing={non_buf_missing[:6]}, unexpected={unexpected[:6]}")
        model = backbone
    else:
        model = AutoModel.from_pretrained(str(snap_dir))

    model.eval()
    return torch, model, tokenizer, snap_dir


def _build_relation_prototypes(onnx_path: Path, tokenizer_path: Path, out_path: Path) -> int:
    import onnxruntime as ort  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415

    tok = Tokenizer.from_file(str(tokenizer_path))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}

    proto_vectors: Dict[str, List[float]] = {}
    dim = 0
    for pred, phrases in _RELATION_PROTOTYPES.items():
        vecs: List[np.ndarray] = []
        for phrase in phrases:
            enc = tok.encode(f"Entity A {phrase} Entity B")
            ids = np.asarray([enc.ids[:64]], dtype=np.int64)
            mask = np.asarray([[1] * len(enc.ids[:64])], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in in_names:
                feed["token_type_ids"] = np.zeros_like(ids, dtype=np.int64)
            out = sess.run(None, feed)[0][0]  # [T, D]
            if out.shape[0] > 4:
                pooled = np.mean(out[2:-2], axis=0)
            else:
                pooled = np.mean(out, axis=0)
            norm = float(np.linalg.norm(pooled))
            if norm > 1e-8:
                vecs.append((pooled / norm).astype(np.float32))
        if vecs:
            centroid = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-8:
                centroid = centroid / norm
            dim = int(centroid.shape[0])
            proto_vectors[pred] = [round(float(x), 6) for x in centroid.tolist()]

    out_path.write_text(json.dumps({"dim": dim, "prototypes": proto_vectors}, ensure_ascii=False), encoding="utf-8")
    return dim


def export_relex_to_onnx(
    model_id: str,
    output_dir: Path,
    opset: int = 17,
    quantize: str = "int8",
) -> None:
    """Exports encoder/relex backbone + tokenizer + quantized ONNX + relation prototypes."""
    try:
        import onnxruntime  # noqa: F401, PLC0415
        from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "Offline export requires `torch`, `transformers`, `onnx`, and `onnxruntime` inside a temporary venv.\n"
            f"Import failure: {exc}"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    torch, model, tokenizer, _snap = _load_encoder_and_tokenizer(model_id, output_dir)

    class _EncoderWrapper(torch.nn.Module):
        def __init__(self, inner) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    wrapper = _EncoderWrapper(model)
    wrapper.eval()
    sample = tokenizer("Pump A causes valve pressure rise", return_tensors="pt")
    dummy_ids = sample["input_ids"]
    dummy_mask = sample["attention_mask"]

    fp32_path = output_dir / "model_fp32.onnx"
    final_path = output_dir / "model.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
        opset_version=int(opset),
        dynamo=False,
    )

    quant_mode = str(quantize or "int8").strip().lower()
    if quant_mode == "int8":
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(final_path),
            weight_type=QuantType.QUInt8,
        )
        fp32_path.unlink(missing_ok=True)
    else:
        fp32_path.replace(final_path)

    hidden_dim = _build_relation_prototypes(final_path, output_dir / "tokenizer.json", output_dir / "relation_prototypes.json")
    meta = {
        "model_id": model_id,
        "quantize": quant_mode,
        "hidden_size": hidden_dim,
        "onnx_bytes": int(final_path.stat().st_size),
        "exported_at": time.time(),
    }
    (output_dir / "relex_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported Relex ONNX artifacts to {output_dir} ({final_path.stat().st_size} bytes, quant={quant_mode}, dim={hidden_dim})")


def main() -> None:
    parser = argparse.ArgumentParser(description="One-shot Relex ONNX exporter for ATLAS")
    parser.add_argument("--model-id", default="knowledgator/gliner-relex-base-v1.0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / ".hermes" / "atlas" / "models" / "relex_onnx",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--quantize", choices=("int8", "none"), default="int8")
    args = parser.parse_args()
    export_relex_to_onnx(args.model_id, Path(args.output_dir).expanduser(), opset=args.opset, quantize=args.quantize)


if __name__ == "__main__":
    main()
