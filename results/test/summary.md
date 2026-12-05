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
- hall buttons (n=85): detection recall 84.7%, correct label on detected 52.8%, end-to-end 44.7%

Most common OCR confusions (gt->pred): 6->(none): 16, 9->(none): 13, 2->(none): 13, 5->(none): 12, 3->(none): 11, 8->(none): 10, 4->(none): 10, 10->(none): 9, 1->(none): 7, 11->(none): 6

## Requested-button selection

Threshold 0.71 (picked on val). Requests: 1427 (each in-scope label present in an image + 1 absent floor per image).

- correct selections: 629
- wrong selections: 20 (1.40% of requests, 3.08% of selections)
- rejected: 778
- coverage: 51.3%

## Inference time

NVIDIA GeForce RTX 3050 Ti Laptop GPU: detect 15.3 ms, recognize 5.6 ms, total 20.9 ms per image
