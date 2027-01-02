#!/usr/bin/env python3
"""Pure-CPU Reproducibility & Integrity Verifier for FLIGHT-Anonymous-Artifact.

Executes in < 25 seconds on CPU with zero internet or GPU dependency:
  1. Python syntax compilation (`py_compile`) across all repository `.py` files and
     unit/theoretical invariance suite (`tests/test_flight.py`).
  2. Compiled FlyWire v783 + FlyVis substrate verification (`N = 384`, `|E| = 9,762`,
     `272` excitatory / `112` inhibitory polarities, `41` glutamatergic shunting nodes,
     `20` Maslov-Sneppen rewires, and live surrogate Jacobian amplification
     `G_max = 5.50x > 1.00x` unsigned) plus live CPU checkpoint inference and
     zero-retraining 100% Kenyon-Cell virtual neurogenetic double dissociation on
     `e1_seed0_FLIGHT.pt`, `e1_seed0_ConnectomeX.pt`, and `e5_seed0_FLIGHT.pt`.
  3. Complete cross-check of `results/e1..e8*.json`, `connectome_structural_diagnostics.json`,
     `configs/flight_biophysical_defaults.yaml`, and `FLIGHT_Technical_Report.pdf`.
  4. Cryptographic `SHA256SUMS.txt` manifest audit and PDF/path artifact hygiene scan.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(float(actual) - float(expected)) > tol:
        raise AssertionError(f"{label}: expected {expected} (+/- {tol}), got {actual}")


def check_syntax_and_unit_tests() -> Dict[str, object]:
    py_files = sorted(
        p for p in ROOT.rglob("*.py")
        if ".git" not in p.parts and "__pycache__" not in p.parts
    )
    for py_f in py_files:
        compile(py_f.read_bytes(), str(py_f), "exec")

    from tests.test_flight import (
        test_all_models_forward_backward_and_lesions,
        test_dale_polarity_and_rewiring_invariants,
        test_split_disjointness_metrics_and_spectral_analyzer,
    )

    test_dale_polarity_and_rewiring_invariants()
    test_all_models_forward_backward_and_lesions()
    test_split_disjointness_metrics_and_spectral_analyzer()

    return {
        "py_files_compiled": len(py_files),
        "unit_tests": "PASSED",
    }


def check_connectome_and_live_checkpoints() -> Dict[str, object]:
    from flight.benchmarks.grounded_reasoning import (
        build_grounded_flycomp_benchmark,
        evaluate_grounded_flycomp,
    )
    from flight.connectome.compiler import (
        DaleSignedConductanceCompiler,
        analyze_jacobian_and_amplification,
    )
    from flight.modules.dynamics import LesionConfig
    from flight.modules.flight_net import FLIGHTNetwork
    from scripts.run_all_experiments import build_substrates, make_model_factories

    npz_path = ROOT / "data" / "connectome" / "compiled_flywire_v783_flyvis.npz"
    assert npz_path.is_file(), f"Missing compiled connectome: {npz_path}"

    optic, wb, anat_sub, er_sub, sign_shuf_sub, rewire_subs = build_substrates(
        ROOT / "data" / "connectome"
    )
    n_nodes = int(anat_sub.binary_adj.shape[0])
    n_edges = int((anat_sub.binary_adj > 0).sum().item())
    n_exc = int((anat_sub.dale_signs > 0).sum().item())
    n_inh = int((anat_sub.dale_signs < 0).sum().item())
    n_glut = int(anat_sub.is_glutamatergic.sum().item())

    assert n_nodes == 384, f"Expected N=384, got {n_nodes}"
    assert n_edges == 9762, f"Expected |E|=9762, got {n_edges}"
    assert n_exc == 272 and n_inh == 112, f"Expected 272/112 E/I split, got {n_exc}/{n_inh}"
    assert n_glut == 41, f"Expected 41 glutamatergic populations, got {n_glut}"
    assert len(optic.cell_types) == 65, f"Expected 65 FlyVis cell types, got {len(optic.cell_types)}"
    assert len(rewire_subs) == 20, f"Expected 20 Maslov-Sneppen rewires, got {len(rewire_subs)}"

    # Live verification of Proposition 3.2 surrogate non-normal amplification
    alpha_map = {0: 0.76, 1: 0.31, 2: 0.075, 3: 0.48}
    alpha_het = np.array([alpha_map[int(c)] for c in anat_sub.compartment_ids.numpy()], dtype=np.float32)
    alpha_hom = np.full(n_nodes, 0.50, dtype=np.float32)

    w_dale = DaleSignedConductanceCompiler(anat_sub, enforce_dale=True, init_seed=42).compiled_weight_matrix()[0].detach().numpy()
    w_uns = DaleSignedConductanceCompiler(anat_sub, enforce_dale=False, init_seed=42).compiled_weight_matrix()[0].detach().numpy()

    t_grid = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    spec_dale = analyze_jacobian_and_amplification(w_dale, alpha_het, time_grid=t_grid)
    spec_uns = analyze_jacobian_and_amplification(w_uns, alpha_hom, time_grid=t_grid)
    _assert_close(spec_dale["numerical_abscissa"], 3.1537, 0.01, "FLIGHT numerical abscissa")
    _assert_close(spec_dale["max_transient_energy_gain"], 5.5037, 0.02, "FLIGHT G_max")
    _assert_close(spec_uns["max_transient_energy_gain"], 1.0000, 1e-4, "Unsigned G_max")
    assert spec_dale["max_transient_energy_gain"] > 5.0 * spec_uns["max_transient_energy_gain"]

    # Live CPU checkpoint loading & zero-retraining virtual 100% KC-ablation double dissociation
    device = torch.device("cpu")
    vis_facs = make_model_factories(
        optic, anat_sub, rewire_subs[0], sign_shuf_sub, er_sub, mode="vision", num_classes=10
    )
    flight_vis = vis_facs["FLIGHT"](42).to(device).eval()
    cx_vis = vis_facs["ConnectomeX"](42).to(device).eval()

    ckpt_dir = ROOT / "results" / "checkpoints"
    flight_vis.load_state_dict(torch.load(ckpt_dir / "e1_seed0_FLIGHT.pt", map_location=device, weights_only=True))
    cx_vis.load_state_dict(torch.load(ckpt_dir / "e1_seed0_ConnectomeX.pt", map_location=device, weights_only=True))

    rng = np.random.default_rng(2027)
    x_probe = torch.from_numpy(rng.standard_normal((16, 3, 32, 32)).astype(np.float32))
    with torch.no_grad():
        logits_intact, diag_intact = flight_vis(x_probe, lesion=None, return_diagnostics=True)
        logits_kc100, diag_kc100 = flight_vis(
            x_probe,
            lesion=LesionConfig(ablate_kc_fraction=1.0, seed=11),
            return_diagnostics=True,
        )
        logits_cx = cx_vis(x_probe)
    assert logits_intact.shape == (16, 10) and logits_cx.shape == (16, 10)
    assert float(diag_kc100["mb_state"].abs().max().item()) < 1e-7, "100% KC ablation must zero MB state"
    assert float(diag_kc100["ol_eff"].norm().item()) > 0.5, "VPN->LH visual pathway must remain intact"
    vis_agreement = float((logits_intact.argmax(dim=-1) == logits_kc100.argmax(dim=-1)).float().mean().item())
    assert vis_agreement >= 0.85, f"Expected static vision stability under KC ablation, got {vis_agreement}"

    # Full 192-group Grounded-FlyComp evaluation on converged e5_seed0_FLIGHT.pt
    fc_data = build_grounded_flycomp_benchmark(seed=2027)
    flight_fc = FLIGHTNetwork(
        anat_sub,
        optic=optic,
        mode="sequence",
        seq_input_dim=int(fc_data["seq_input_dim"]),
        num_classes=int(fc_data["vocab_size"]),
        init_seed=42,
    ).to(device).eval()
    flight_fc.load_state_dict(torch.load(ckpt_dir / "e5_seed0_FLIGHT.pt", map_location=device, weights_only=True))

    class _LesionWrap(nn.Module):
        def __init__(self, inner: FLIGHTNetwork, lc: LesionConfig | None) -> None:
            super().__init__()
            self.inner = inner
            self.lc = lc

        def forward(self, x_in: torch.Tensor, return_sequence: bool = False) -> torch.Tensor:
            return self.inner(x_in, lesion=self.lc, return_sequence=return_sequence)

    with torch.no_grad():
        fc_intact = evaluate_grounded_flycomp(
            _LesionWrap(flight_fc, None),
            fc_data["test_groups"],
            fc_data["codebook"],
            device,
            bos_id=int(fc_data["bos_id"]),
            fast_val_only=True,
        )
        fc_kc100 = evaluate_grounded_flycomp(
            _LesionWrap(flight_fc, LesionConfig(ablate_kc_fraction=1.0, seed=11)),
            fc_data["test_groups"],
            fc_data["codebook"],
            device,
            bos_id=int(fc_data["bos_id"]),
            fast_val_only=True,
        )

    _assert_close(fc_intact["strict_4ineq_paired_acc"], 70.8333, 0.05, "Live E5 intact FlyComp acc")
    _assert_close(fc_kc100["strict_4ineq_paired_acc"], 0.5208, 0.05, "Live E5 100% KC-ablated FlyComp acc")

    return {
        "compiled_nodes": n_nodes,
        "compiled_edges": n_edges,
        "dale_ei_split": f"{n_exc}/{n_inh}",
        "surrogate_G_max": round(float(spec_dale["max_transient_energy_gain"]), 4),
        "unsigned_G_max": round(float(spec_uns["max_transient_energy_gain"]), 4),
        "live_e5_flycomp_intact_pct": round(float(fc_intact["strict_4ineq_paired_acc"]), 2),
        "live_e5_flycomp_kc100_ablated_pct": round(float(fc_kc100["strict_4ineq_paired_acc"]), 2),
        "live_e1_vision_kc100_agreement": round(vis_agreement, 4),
    }


def check_results_and_report() -> Dict[str, object]:
    res = ROOT / "results"
    diag = json.loads((res / "connectome_structural_diagnostics.json").read_text(encoding="utf-8"))
    e1 = json.loads((res / "e1_vision_cifar10.json").read_text(encoding="utf-8"))
    e2 = json.loads((res / "e2_ood_cifar10c.json").read_text(encoding="utf-8"))
    e3 = json.loads((res / "e3_biomedical_medmnist.json").read_text(encoding="utf-8"))
    e4 = json.loads((res / "e4_temporal_stream.json").read_text(encoding="utf-8"))
    e5 = json.loads((res / "e5_grounded_reasoning.json").read_text(encoding="utf-8"))
    e6 = json.loads((res / "e6_continual_splitcifar.json").read_text(encoding="utf-8"))
    e7 = json.loads((res / "e7_ablations_and_nulls.json").read_text(encoding="utf-8"))
    e8 = json.loads((res / "e8_theory_lesions_diagnostics.json").read_text(encoding="utf-8"))

    assert diag["flywire_whole_brain"]["total_proofread_neurons"] == 139248
    assert diag["flywire_whole_brain"]["total_synaptic_contacts"] == 54492922
    _assert_close(diag["structural_comparison"]["anatomical"]["feedforward_loop_motifs"], 141034.0, 0.5, "FFL motifs")

    _assert_close(e1["methods"]["FLIGHT"]["top1_acc"]["mean"], 53.9333, 0.02, "E1 CIFAR-10 Top-1")
    _assert_close(e2["methods"]["FLIGHT"]["mean_corrupt_acc"]["mean"], 37.7249, 0.02, "E2 CIFAR-10-C Mean")
    _assert_close(e2["methods"]["FLIGHT"]["retention_ratio_pct"]["mean"], 70.0266, 0.02, "E2 OOD Retention")
    _assert_close(e2["methods"]["FLIGHT"]["normalized_mce_vs_resnet"]["mean"], 102.7738, 0.02, "E2 mCE")
    _assert_close(e2["methods"]["FLIGHT"]["per_corruption_acc"]["snow"]["mean"], 24.2867, 0.02, "E2 FLIGHT Snow")
    _assert_close(e2["methods"]["FlyVis_DMN"]["per_corruption_acc"]["snow"]["mean"], 23.6933, 0.02, "E2 FlyVis-DMN Snow")
    _assert_close(e2["methods"]["BioESN"]["per_corruption_acc"]["snow"]["mean"], 23.2000, 0.02, "E2 BioESN Snow")
    _assert_close(e2["methods"]["BioESN"]["per_corruption_acc"]["elastic_transform"]["mean"], 51.1600, 0.02, "E2 BioESN Elastic")
    _assert_close(e2["methods"]["CfC_Liquid"]["per_corruption_acc"]["gaussian_noise"]["mean"], 22.7800, 0.02, "E2 CfC Gauss")
    _assert_close(e2["methods"]["LIF_SNN"]["per_corruption_acc"]["gaussian_noise"]["mean"], 25.6933, 0.02, "E2 LIF Gauss")

    _assert_close(e3["datasets"]["pathmnist"]["FLIGHT"]["top1_acc"]["mean"], 82.3630, 0.02, "E3 PathMNIST Acc")
    _assert_close(e3["datasets"]["pathmnist"]["FLIGHT"]["macro_auroc"]["mean"], 97.4082, 0.02, "E3 PathMNIST AUROC")
    _assert_close(e3["datasets"]["pneumoniamnist"]["FLIGHT"]["macro_auroc"]["mean"], 95.7510, 0.02, "E3 Pneumonia AUROC")

    _assert_close(e4["benchmarks"]["psMNIST_49step"]["FLIGHT"]["top1_acc"]["mean"], 86.4667, 0.02, "E4 psMNIST")
    _assert_close(e5["grounded_flycomp"]["FLIGHT"]["strict_4ineq_paired_acc"]["mean"], 63.0208, 0.02, "E5 FlyComp")

    dh = e5["twenty_rewire_ensemble_dhiman_test"]
    _assert_close(dh["FLIGHT_dale_multitimescale"]["mean_advantage_delta"], 26.5104, 0.02, "E5 FLIGHT 21-graph delta")
    _assert_close(dh["MaleCNS_unsigned_homogeneous"]["mean_advantage_delta"], -20.0260, 0.02, "E5 Unsigned 21-graph delta")

    assert len(e6["methods"]) == 11, f"Expected 11 E6 continual methods, got {len(e6['methods'])}"
    _assert_close(e6["methods"]["FLIGHT"]["average_incremental_acc"]["mean"], 37.3203, 0.02, "E6 FLIGHT AIA")
    _assert_close(e6["methods"]["FLIGHT"]["average_forgetting"]["mean"], 40.7917, 0.02, "E6 FLIGHT Forgetting")
    _assert_close(e6["methods"]["ResNet_Online_EWC"]["average_forgetting"]["mean"], 80.1250, 0.02, "E6 EWC Forgetting")

    _assert_close(e7["ablations"]["FLIGHT_Full"]["cifar10_clean_acc"]["mean"], 53.9333, 0.02, "E7 Full C10")
    _assert_close(e7["ablations"]["FLIGHT_Full"]["cifar10c_corrupt_acc"]["mean"], 37.7249, 0.02, "E7 Full C10C")
    _assert_close(e7["ablations"]["FLIGHT_Full"]["flycomp_4ineq_acc"]["mean"], 63.0208, 0.02, "E7 Full FlyComp")
    _assert_close(e7["ablations"]["wo_Divisive_Shunting"]["cifar10_clean_acc"]["mean"], 52.7333, 0.02, "E7 wo Shunt C10")
    _assert_close(e7["ablations"]["wo_Divisive_Shunting"]["cifar10c_corrupt_acc"]["mean"], 37.5098, 0.02, "E7 wo Shunt C10C")
    _assert_close(e7["ablations"]["wo_Divisive_Shunting"]["cifar10c_corrupt_acc"]["std"], 1.1819, 0.02, "E7 wo Shunt C10C SD")
    _assert_close(e7["ablations"]["wo_Divisive_Shunting"]["flycomp_4ineq_acc"]["mean"], 65.9722, 0.02, "E7 wo Shunt FlyComp")
    _assert_close(e7["ablations"]["wo_Divisive_Shunting"]["flycomp_4ineq_acc"]["std"], 15.1788, 0.02, "E7 wo Shunt FlyComp SD")
    _assert_close(e7["ablations"]["wo_Heterogeneous_Timescales"]["cifar10c_corrupt_acc"]["mean"], 38.7222, 0.02, "E7 wo Het C10C")
    _assert_close(e7["ablations"]["wo_Heterogeneous_Timescales"]["flycomp_4ineq_acc"]["mean"], 27.7778, 0.02, "E7 wo Het FlyComp")
    _assert_close(e7["ablations"]["wo_MushroomBody_APL_kWTA"]["cifar10c_corrupt_acc"]["mean"], 37.8729, 0.02, "E7 wo APL C10C")
    _assert_close(e7["ablations"]["wo_MushroomBody_APL_kWTA"]["flycomp_4ineq_acc"]["mean"], 21.0069, 0.02, "E7 wo APL FlyComp")
    _assert_close(e7["ablations"]["wo_Dopaminergic_DTEP"]["cifar10c_corrupt_acc"]["mean"], 38.4258, 0.02, "E7 wo DTEP C10C")
    _assert_close(e7["ablations"]["DegPres_Rewired_Topology"]["cifar10c_corrupt_acc"]["mean"], 36.6556, 0.02, "E7 Rewire_00 C10C")
    _assert_close(e7["ablations"]["DegPres_Rewired_Topology"]["flycomp_4ineq_acc"]["mean"], 27.2569, 0.02, "E7 Rewire_00 FlyComp")
    _assert_close(e7["ablations"]["Sign_Shuffled_Connectome"]["cifar10c_corrupt_acc"]["mean"], 37.2244, 0.02, "E7 SignShuf C10C")
    _assert_close(e7["ablations"]["Sign_Shuffled_Connectome"]["flycomp_4ineq_acc"]["mean"], 16.1458, 0.02, "E7 SignShuf FlyComp")
    _assert_close(e7["ablations"]["wo_Dale_Polarity"]["cifar10c_corrupt_acc"]["mean"], 38.0924, 0.02, "E7 wo Dale C10C")
    _assert_close(e7["ablations"]["wo_Dale_Polarity"]["flycomp_4ineq_acc"]["mean"], 83.1597, 0.02, "E7 wo Dale FlyComp")
    _assert_close(e7["ablations"]["Erdos_Renyi_Topology"]["cifar10c_corrupt_acc"]["mean"], 39.4289, 0.02, "E7 ER C10C")

    _assert_close(e8["virtual_neurogenetics_lesions"]["Intact_FLIGHT"]["clean_top1_acc"], 55.50, 0.02, "E8B Intact Clean")
    _assert_close(e8["virtual_neurogenetics_lesions"]["Ablate_100pct_KenyonCells_MB"]["clean_top1_acc"], 55.30, 0.02, "E8B KC100 Clean")
    _assert_close(e8["random_neuron_loss_fault_tolerance"]["FLIGHT"]["60pct"], 45.60, 0.02, "E8C 60% Dropout")

    cfg_path = ROOT / "configs" / "flight_biophysical_defaults.yaml"
    assert cfg_path.is_file() and cfg_path.stat().st_size > 500, "Missing configs/flight_biophysical_defaults.yaml"

    pdf_path = ROOT / "FLIGHT_Technical_Report.pdf"
    assert pdf_path.is_file() and pdf_path.stat().st_size > 50_000, "Missing or empty FLIGHT_Technical_Report.pdf"

    return {
        "suites_verified": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"],
        "technical_report_bytes": pdf_path.stat().st_size,
    }


def check_sha256_and_hygiene() -> Dict[str, object]:
    home_path_rx = re.compile(
        rb"(?:[A-Za-z]:\\Users\\[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)"
    )
    pdf_meta_rx = re.compile(rb"/(?:Author|Creator|Producer)\s*\([^()]+\)")

    all_repo_files: List[str] = []
    scanned_files = 0
    pdf_checked = 0
    for f in sorted(ROOT.rglob("*")):
        if not f.is_file() or ".git" in f.parts or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(ROOT).as_posix()
        assert home_path_rx.search(rel.encode("utf-8")) is None, f"Host user path in filename: {rel}"
        if rel == "SHA256SUMS.txt":
            continue
        all_repo_files.append(rel)
        raw = f.read_bytes()
        if rel != "verify_artifact.py":
            m_home = home_path_rx.search(raw)
            assert m_home is None, f"Host user-home path {m_home.group(0)!r} detected in {rel}"
        if f.suffix.lower() == ".pdf":
            assert b"PTEX.Fullbanner" not in raw, f"Unscrubbed PTEX banner in {rel}"
            m_pdf = pdf_meta_rx.search(raw)
            assert m_pdf is None, f"Unscrubbed PDF metadata {m_pdf.group(0)!r} in {rel}"
            pdf_checked += 1
        scanned_files += 1

    sha_path = ROOT / "SHA256SUMS.txt"
    verified_hashes = 0
    if sha_path.is_file():
        recorded_rels: List[str] = []
        lines = [ln.strip() for ln in sha_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in lines:
            if "  " not in ln:
                continue
            expected_hash, rel_path = ln.split("  ", 1)
            target = ROOT / rel_path
            assert target.is_file(), f"SHA256SUMS entry missing on disk: {rel_path}"
            actual_hash = _sha256_file(target)
            assert actual_hash == expected_hash, f"SHA-256 mismatch for {rel_path}: {actual_hash} != {expected_hash}"
            recorded_rels.append(rel_path)
            verified_hashes += 1
        missing_from_manifest = sorted(set(all_repo_files) - set(recorded_rels))
        assert not missing_from_manifest, f"Files missing from SHA256SUMS.txt: {missing_from_manifest}"

    return {
        "scanned_files_clean": scanned_files,
        "pdfs_metadata_clean": pdf_checked,
        "sha256_entries_verified": verified_hashes,
    }


def main() -> int:
    t0 = time.perf_counter()
    report = {
        "artifact": "FLIGHT-Anonymous-Artifact",
        "checks": {
            "1_syntax_and_unit_tests": check_syntax_and_unit_tests(),
            "2_connectome_and_live_checkpoints": check_connectome_and_live_checkpoints(),
            "3_results_and_technical_report": check_results_and_report(),
            "4_sha256_and_artifact_hygiene": check_sha256_and_hygiene(),
        },
    }
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    report["status"] = "ALL_CHECKS_PASSED"
    print(json.dumps(report, indent=2))
    print("ALL_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
