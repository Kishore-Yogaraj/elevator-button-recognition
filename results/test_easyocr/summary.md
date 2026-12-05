# Results: test split, recognizer = easyocr

## Recognition

- Full-number accuracy on **ground-truth** crops: **31.8%** (1194 numeric buttons)
- floor buttons (n=1194): detection recall 97.8%, correct label on detected 32.7%, end-to-end 32.0%
- hall buttons (n=85): detection recall 84.7%, correct label on detected 50.0%, end-to-end 42.4%

Most common OCR confusions (gt->pred): 1->4: 32, 2->4: 13, 5->3: 13, 3->0: 12, 11->4: 12, 2->3: 11, 9->0: 9, 5->6: 9, 7->4: 9, 3->4: 9

## Requested-button selection

Threshold 0.85 (picked on val). Requests: 1427 (each in-scope label present in an image + 1 absent floor per image).

- correct selections: 159
- wrong selections: 9 (0.63% of requests, 5.36% of selections)
- rejected: 1259
- coverage: 13.0%

## Inference time

NVIDIA GeForce RTX 3050 Ti Laptop GPU: detect 18.7 ms, recognize 257.1 ms, total 275.9 ms per image
