# Fixed semantic teacher and independent judge

Six-head GELU classifiers trained on the7,757-image manifest train split.
`teacher.pt` supplies image CE gradients; `judge.pt` has independent weights and
seed and never supplies generator gradients. Roles, original labels, training
names, fingerprints and validation scores are embedded in each file.

Overall validation accuracy is87–99% per head; see the two metrics files.
Coarse presence/length validation is preserved separately. Bald recall is only
3/7 in both original fine-class models: do not interpret their automatic bald
success rates as reliable visual compliance. Short and long coarse judge recall
is347/361 and189/191 respectively. Scores on real validation images do not
guarantee scores on generated images. No classifier is retrained by packaging.
