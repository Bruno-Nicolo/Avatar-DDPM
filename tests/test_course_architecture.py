"""Prevent parameter-free activation changes from silently reinterpreting weights."""

import tempfile
import unittest
from pathlib import Path

import torch

from avatar_diffusion.attribute_probe import AttributeProbe, load_probe
from avatar_diffusion.conditional_unet import ConditionalUNet
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.reference_model import ReferenceConditionalUNet, ReferenceAttributeProbe
from avatar_diffusion.sample_conditional import load_model, load_reference_model


class CourseArchitectureTests(unittest.TestCase):
    def test_new_networks_use_course_activations(self):
        for model in (UNet(8), ConditionalUNet(8, 6, 8), AttributeProbe()):
            self.assertFalse(any(isinstance(layer, torch.nn.SiLU) for layer in model.modules()))
            self.assertTrue(any(isinstance(layer, torch.nn.GELU) for layer in model.modules()))

    def test_checkpoint_loaders_reject_the_opposite_architecture(self):
        config = {"base_channels": 8, "timesteps": 25,
                  "text": {"tokens": ["<pad>", "<unk>", "<bos>", "<eos>", "avatar"],
                           "max_length": 6}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            for reference in (False, True):
                cls = ReferenceConditionalUNet if reference else ConditionalUNet
                model = DDPM(cls(5, 6, 8), 25)
                declaration = {} if reference else {"architecture": "gelu_course"}
                torch.save({"config": {**config, **declaration}, "model": model.state_dict()}, path)
                loader = load_reference_model if reference else load_model
                wrong_loader = load_model if reference else load_reference_model
                loaded, _, _ = loader(path)
                self.assertEqual(list(loaded.state_dict()), list(model.state_dict()))
                with self.assertRaises(ValueError):
                    wrong_loader(path)

    def test_judge_architecture_is_checked_independently(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.pt"
            for reference in (False, True):
                model = ReferenceAttributeProbe() if reference else AttributeProbe()
                declaration = {} if reference else {"activation": "gelu"}
                torch.save({"model": model.state_dict(), **declaration}, path)
                load_probe(path, reference=reference)
                with self.assertRaises(ValueError):
                    load_probe(path, reference=not reference)
