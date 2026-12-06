# Results: test split, recognizer = crnn

## Detection

| class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| button | 0.923 | 0.943 | 0.967 | 0.713 |
| car_panel | 0.836 | 0.905 | 0.908 | 0.663 |
| hall_panel | 0.677 | 0.600 | 0.593 | 0.406 |
| all | 0.812 | 0.816 | 0.823 | 0.594 |

## Recognition

- Full-number accuracy on **ground-truth** crops: **71.7%** (1194 numeric buttons)
- floor buttons (n=1194): detection recall 97.8%, correct label on detected 70.5%, end-to-end 69.0%
- hall buttons (n=85): detection recall 84.7%, correct label on detected 55.6%, end-to-end 47.1%

Most common OCR confusions (gt->pred): 6->(none): 16, 9->(none): 13, 2->(none): 13, 5->(none): 12, 3->(none): 11, 8->(none): 10, 4->(none): 10, 10->(none): 9, 1->(none): 7, 11->(none): 6

## Requested-button selection

Requests per image: every in-scope label present (floor numbers, Up, Down), plus one floor number that is absent, plus Up or Down on images without hallway buttons (correct answer: reject). Thresholds were picked on val and fixed.

| requests | threshold | n | correct | wrong | rejected | wrong rate | coverage |
|---|---|---|---|---|---|---|---|
| floor | 0.71 | 1349 | 612 | 20 | 717 | 1.48% | 53.4% |
| hall | 0.60 | 236 | 28 | 1 | 207 | 0.42% | 35.9% |
| all | 0.71 / 0.60 | 1585 | 640 | 21 | 924 | 1.32% | 52.2% |

## Inference time

NVIDIA GeForce RTX 3050 Ti Laptop GPU: detect 15.2 ms, recognize 5.8 ms, total 21.0 ms per image
