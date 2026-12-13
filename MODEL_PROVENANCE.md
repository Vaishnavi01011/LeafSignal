# Deployed field-adapted model (v2)

- Architecture: MobileNetV3 Small, 38 output classes, RGB 224 × 224, ImageNet normalization.
- Original Milestone 02 fine-tuning run: PlantVillage validation accuracy 97.08%, macro-F1 96.11%.
- Separate PlantVillage retraining run used as the starting checkpoint for the field adaptation: 96.86% validation accuracy, 95.87% macro-F1. These figures are not the field v2 model's accuracy.
- Field fine-tuning: final feature block and classifier; 25 mapped PlantDoc classes; approximate near-duplicate filtering; 1,633 train / 409 validation / 215 test images; CPU; no PlantVillage replay.
- Selected epoch: 9 of 10, by validation macro-F1.
- Final PlantDoc validation: accuracy 41.08%, macro-F1 39.39%.
- Held-out PlantDoc test on the same set: before 13.95% accuracy / 13.16% macro-F1; after 43.26% / 43.18%.
- Final weight: artifacts/best_mobilenet_field_v2.pth
- SHA-256: a799db5cd2b1ade6ac5c18e798919cb72ac44bb750bf956a78a8e0b999ab554c

## Limitations and verification

The field model still misclassified three repeated broad-scene diagnostic inputs. On the later three close-up parity inputs, two source-labelled predictions matched and the potato disease did not. All three Flask parity checks passed, with exact image hashes and all 38 probabilities matching to three decimal places. Three further external photos were tested; two predictions were incorrect and the tomato disease was not independently known. The invalid-file handling passed; measured CPU inference was 149.44 ms. PlantVillage retention was not assessed after field adaptation.

These are measurements reported in the student's Colab and Windows terminal outputs. The notebook's historical outputs are preserved; the cleaned notebook was not retrained. Accuracy from the original or intermediate models must not be attributed to the final field checkpoint.
