# Demo checkpoint selection

- Keep the demo on the best evaluated model available, as requested by the user.
- Update `avatar_diffusion/demo.py` and its documentation when a better model is verified. Keep the checkpoint choice explicit; do not select the newest experimental weights automatically.
- Compare measured image quality and prompt conditioning, and document any tradeoff. Using a checkpoint in the demo does not change a failed experimental acceptance result.
- The current demo choice is `checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt`, selected for the verified quality/control tradeoff. CFG guidance 2 has a lower validation KID but worsens independent edits and unedited color preservation; it fails the agreed semantic gate. Rejected CFG, partial-caption, attention, projection and velocity pilots must not replace the demo without new evidence.
- The 512-image stratified 8k pilot improves paired color edits (12.5% → 29.7%) but worsens KID (0.0692 → 0.1047) and fails the complete semantic gate. Its checkpoint is saved for reproducible further experiments; it must not replace the current demo on this evidence.
- The stratified 512-image 16k continuation has the lowest measured validation KID (0.03294) and better original-prompt accuracy, but fails the frozen unedited-attribute preservation gate against the demo; its duration comparison also fails semantic preservation and diversity retention. Both predeclared decisions must pass before promotion. Preserve these measured gains and limitations; do not automatically replace the demo based on KID alone.
