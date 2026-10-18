"""Semantic equivalence, visibility masks, and frozen image-supervision gradients."""
import unittest

import torch

from avatar_diffusion.attribute_conditioning import FIELDS, LABELS, CLASS_IDS, SemanticProbe, semantic_targets, conditioning_loss
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.ddpm import DDPM


class Prediction(torch.nn.Module):
    def __init__(self, noise):
        super().__init__()
        self.noise = torch.nn.Parameter(noise.clone())

    def forward(self, images, steps):
        return self.noise


class AttributeConditioningTests(unittest.TestCase):
    def test_floor_changes_only_high_noise_semantic_gradient(self):
        torch.set_num_threads(1)
        torch.manual_seed(10)
        clean = torch.rand(2, 3, 32, 32) - .5
        noise = torch.randn_like(clean)
        model = DDPM(Prediction(noise), 100)
        teacher = SemanticProbe().eval().requires_grad_(False)
        targets = torch.zeros(2, len(FIELDS), dtype=torch.long)
        for level in (20, 99):
            times = torch.full((2,), level, dtype=torch.long)
            losses, grads, mses = [], [], []
            for floor in (0., .001):
                mse, parts = conditioning_loss(model, teacher, clean, times, noise, None, targets,
                                                {'hair': .03}, alpha_floor=floor)
                losses.append(parts['hair'])
                grads.append(torch.autograd.grad(parts['hair'], model.denoiser.noise)[0])
                mses.append(mse.detach())
            self.assertTrue(torch.equal(*mses))
            ratio = max(float(model.cumulative_alphas[level]), .001) / float(model.cumulative_alphas[level])
            torch.testing.assert_close(losses[1], losses[0] * ratio)
            torch.testing.assert_close(grads[1], grads[0] * ratio)
            self.assertGreater(float(grads[0].norm()), 0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_omitted_attributes_have_zero_gradient_and_presence_accepts_any_beard(self):
        from avatar_diffusion.attribute_conditioning import semantic_cross_entropy
        targets = torch.full((2, len(FIELDS)), -1)
        logits = torch.randn(2, len(LABELS['face_shape']), requires_grad=True)
        loss = semantic_cross_entropy(logits, targets, 'face_shape').sum()
        loss.backward()
        self.assertEqual(logits.grad.abs().sum().item(), 0)
        absent = LABELS['facial_hair'].index('no facial hair')
        values = torch.full((2, len(LABELS['facial_hair'])), -10.)
        values[0, 0] = values[1, 2] = 10.
        presence = {'facial_hair': torch.ones(2, dtype=torch.long)}
        positive = semantic_cross_entropy(values, targets, 'facial_hair', presence)
        self.assertTrue((positive < 1e-5).all())
        values[:, absent] = 20.
        self.assertTrue((semantic_cross_entropy(values, targets, 'facial_hair', presence) > 9).all())

    def test_caption_equivalent_variants_share_targets(self):
        for field in FIELDS:
            for a in range(len(CLASS_IDS[field])):
                for b in range(len(CLASS_IDS[field])):
                    self.assertEqual(CLASS_IDS[field][a] == CLASS_IDS[field][b],
                                     ATTRIBUTE_LABELS[field][a] == ATTRIBUTE_LABELS[field][b])
        self.assertLess(len(LABELS['hair']), ATTRIBUTE_VARIANTS['hair'])

    def test_bald_hair_color_has_no_gradient(self):
        torch.set_num_threads(1)
        torch.manual_seed(10)
        attributes = {field: 0 for field in ATTRIBUTE_VARIANTS}
        targets = torch.tensor([semantic_targets(attributes), semantic_targets(attributes)])
        self.assertEqual(targets[0, FIELDS.index('hair_color')].item(), -1)
        clean = torch.rand(2, 3, 32, 32) - .5
        noise = torch.randn_like(clean)
        model = DDPM(Prediction(noise), 100)
        teacher = SemanticProbe().eval().requires_grad_(False)
        before = {key: value.clone() for key, value in teacher.state_dict().items()}
        mse, parts = conditioning_loss(model, teacher, clean, torch.tensor([5, 15]), noise, None, targets,
                                       {'hair_color': .01, 'face_color': .01})
        self.assertEqual(parts['hair_color'].item(), 0)
        parts['hair_color'].backward(retain_graph=True)
        self.assertEqual(model.denoiser.noise.grad.abs().sum().item(), 0)
        model.zero_grad()
        parts['face_color'].backward()
        self.assertGreater(model.denoiser.noise.grad.abs().sum().item(), 0)
        self.assertTrue(all(parameter.grad is None for parameter in teacher.parameters()))
        self.assertTrue(all(torch.equal(value, before[key]) for key, value in teacher.state_dict().items()))

    def test_eligibility_requires_accuracy_macro_recall_and_all_classes(self):
        from experiments.local_attribute_conditioning import qualify
        thresholds = {field: {'accuracy': .85, 'macro_recall': .75} for field in FIELDS}
        scores = {field: {'accuracy': .95, 'macro_recall': .90,
                          'class_counts': [10] * len(LABELS[field])} for field in FIELDS}
        self.assertTrue(all(qualify(scores, {'teacher_gates': thresholds}).values()))
        scores['hair']['macro_recall'] = .70
        scores['face_shape']['class_counts'][0] = 0
        result = qualify(scores, {'teacher_gates': thresholds})
        self.assertFalse(result['hair'])
        self.assertFalse(result['face_shape'])
        self.assertTrue(result['face_color'])

    def test_counterfactual_changes_one_semantic_attribute_and_avoids_ood(self):
        from experiments.local_attribute_conditioning import edited_attributes
        attributes = {field: 0 for field in ATTRIBUTE_VARIANTS}
        manifest = {'split': {'heldout_pairs': [[1, 0]]}}
        edited = edited_attributes(attributes, 'face_color', manifest)
        self.assertNotEqual(edited['face_color'], 0)
        self.assertNotEqual(edited['face_color'], 1)
        self.assertEqual({key: value for key, value in edited.items() if key != 'face_color'},
                         {key: value for key, value in attributes.items() if key != 'face_color'})
