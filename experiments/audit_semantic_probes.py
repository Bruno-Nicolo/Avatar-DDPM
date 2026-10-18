"""Diagnose frozen semantic probes without changing their saved weights or reports."""

import copy
import json
from pathlib import Path

import torch

from avatar_diffusion.attribute_conditioning import SemanticProbe
from avatar_diffusion.reproducibility import configure
from experiments.local_attribute_conditioning import ROOT, RUN, PROTOCOL, load_data, targets_for, measure, qualify, write_json, verify_sources


def main():
    configure(42, 4)
    protocol = json.loads(PROTOCOL.read_text())
    verify_sources(protocol)
    data, validation = load_data(protocol)
    data.cache_images()
    validation.cache_images()
    labels, val_labels = targets_for(data), targets_for(validation)
    output = RUN / "classifier-audit"
    output.mkdir(exist_ok=True)
    report = {}
    for role in ("teacher", "judge"):
        saved = torch.load(RUN / role / "probe.pt", weights_only=True)
        model = SemanticProbe().eval()
        model.load_state_dict(saved["model"])
        baseline = {"train": measure(model, data._cached_images, labels, "cpu"),
                    "validation": measure(model, validation._cached_images, val_labels, "cpu")}
        calibrated = copy.deepcopy(model)
        calibrated.train()
        for layer in calibrated.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum = None
        # Exactly equal train-only batches; no tiny last batch or validation statistics.
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(42))
        with torch.no_grad():
            for indices in order.split(125):
                calibrated(data._cached_images[indices])
        after = {"train": measure(calibrated, data._cached_images, labels, "cpu"),
                 "validation": measure(calibrated, validation._cached_images, val_labels, "cpu")}
        before_eligible = qualify(baseline["validation"], protocol)
        after_eligible = qualify(after["validation"], protocol)
        report[role] = {"baseline": baseline, "train_only_batchnorm_calibration": after,
                        "baseline_eligible": before_eligible, "calibrated_eligible": after_eligible}
        for field in before_eligible:
            print(role, field, "train=%.1f val=%.1f recalibrated_val=%.1f" % (
                100*baseline["train"][field]["accuracy"], 100*baseline["validation"][field]["accuracy"],
                100*after["validation"][field]["accuracy"]), flush=True)
    common = [field for field in report["teacher"]["calibrated_eligible"]
              if report["teacher"]["calibrated_eligible"][field] and report["judge"]["calibrated_eligible"][field]]
    report["common_calibrated_eligible"] = common
    report["qualification_passed"] = "face_color" in common and len(common) >= 3
    write_json(output / "metrics.json", report)
    print("Calibrated common eligible:", common, "qualification_passed:", report["qualification_passed"], flush=True)


if __name__ == "__main__":
    main()
