Place the Tata Steel AI hackathon files here (not redistributed in this repository):

- `train_original.csv`: 1,352 labelled coils (CoilID, X1..X49, Y)
- `test.csv`: 339 unlabelled coils (CoilID, X1..X49)
- `final_pseudo_labeled_train.csv`: the training set after the pipeline's multi-round pseudo-labelling
  (1,419 coils: the originals plus 67 confidently pseudo-labelled test coils). The final notebook
  regenerates it from `train.csv` if it is missing.
