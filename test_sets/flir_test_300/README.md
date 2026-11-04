# FLIR ADAS v2 - 300-frame cross-dataset test set

300 frames sampled evenly from the 8 videos of FLIR ADAS v2 `video_thermal_test` (640x512, 8-bit thermal).
This split is held out by the project's detector (trained on images_thermal_train) and unseen by all VLMs
(fine-tuned on LYNRED). Conditions from FLIR's video tags: night+fog, night+rain, day, dawn, untagged.
- `counts`: person / car box counts from FLIR's human COCO annotations (FLIR has no pole class).
- `boxes.json`: all FLIR boxes in pixel xyxy. `caption` is empty: FLIR has no reference captions.
