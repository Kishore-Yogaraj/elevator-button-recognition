# Results: test split, recognizer = easyocr

## Recognition

- Full-number accuracy on **ground-truth** crops: **31.8%** (1194 numeric buttons)
- floor buttons (n=1194): detection recall 97.8%, correct label on detected 32.7%, end-to-end 32.0%
- hall buttons (n=85): detection recall 84.7%, correct label on detected 52.8%, end-to-end 44.7%

Most common OCR confusions (gt->pred): 1->4: 32, 2->4: 13, 5->3: 13, 3->0: 12, 11->4: 12, 2->3: 11, 9->0: 9, 5->6: 9, 7->4: 9, 3->4: 9

## Requested-button selection

Requests per image: every in-scope label present (floor numbers, Up, Down), plus one floor number that is absent, plus Up or Down on images without hallway buttons (correct answer: reject). Thresholds were picked on val and fixed.

| requests | threshold | n | correct | wrong | rejected | wrong rate | coverage |
|---|---|---|---|---|---|---|---|
| floor | 0.85 | 1349 | 159 | 10 | 1180 | 0.74% | 13.9% |
| hall | 0.60 | 236 | 27 | 1 | 208 | 0.42% | 34.6% |
| all | 0.85 / 0.60 | 1585 | 186 | 11 | 1388 | 0.69% | 15.2% |

## Inference time

NVIDIA GeForce RTX 3050 Ti Laptop GPU: detect 17.6 ms, recognize 227.0 ms, total 244.6 ms per image
