# Accuracy improvement plan

Current notebook result:

- Regular accuracy: 59%
- Balanced accuracy: 62.08%
- PCA variance retained: only 34.11%
- Training balanced accuracy after SMOTE: 75.88%

The gap between training and test performance shows that adding more GA
generations is unlikely to be the best next step.

## Highest-impact training changes

1. Split by source image ID before creating crops.

   Several annotations can come from one image. A random crop-level split can
   put objects from the same photograph in both train and test sets. Use a
   group-aware split with `image_id` as the group.

2. Fit preprocessing on training data only.

   Extract MobileNetV2 features, split them, then fit PCA on `X_train_raw`.
   Transform validation and test data with that fitted PCA. The current
   notebook fits PCA before the split, which leaks test-set information.

3. Retain more feature information.

   Sixteen PCA components preserve only 34.11% of the variance. Test 32, 64,
   128, and 256 components using the validation set. Start with 128. The demo
   now detects the saved PCA input dimension automatically.

4. Add a validation set for GA fitness.

   The GA currently optimizes balanced accuracy on synthetic SMOTE training
   samples. Select the best chromosome using untouched validation balanced
   accuracy and use early stopping. Do not tune against the test set.

5. Compare SMOTE with class weighting.

   SMOTE in PCA feature space can create unrealistic feature vectors. Run one
   experiment without SMOTE and optimize a class-balanced cross-entropy
   objective. Keep the approach with the best validation macro F1.

6. Match training and inference framing.

   Training uses tight object bounding boxes, but users upload full images.
   The demo now averages predictions over centered crops and horizontal flips.
   For a larger gain, train with crops that include 10-25% surrounding context
   and random crop/brightness/rotation augmentation.

## Evaluation

Report regular accuracy, balanced accuracy, macro F1, per-class recall, and the
confusion matrix. Keep one untouched image-level test split for the final
number. Glass precision (25%) and Plastic recall (54%) are the first class
metrics to watch.
