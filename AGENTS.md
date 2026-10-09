# Demo checkpoint selection

- Keep the demo on the best evaluated model available, as requested by the user.
- Update `avatar_diffusion/demo.py` and its documentation when a better model is verified. Keep the checkpoint choice explicit; do not select the newest experimental weights automatically.
- Compare measured image quality and prompt conditioning, and document any tradeoff. Using a checkpoint in the demo does not change a failed experimental acceptance result.
- The current demo choice is `checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt`, selected for the verified quality/control tradeoff. CFG guidance 2 has a lower validation KID but worsens independent edits and unedited color preservation; it fails the agreed semantic gate. Rejected CFG, partial-caption, attention, projection and velocity pilots must not replace the demo without new evidence.
