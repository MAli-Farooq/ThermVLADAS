# C3I Thermal Automotive Dataset (NUIG) - 300-frame cross-dataset test set

Built for the thermal VLM paper. 300 annotated 640x480 LWIR frames sampled evenly through each annotated recording:
Daytime-M1 30 (roadside camera), Daytime-M2 90, Extra-Annotated-Frames-M2 60 (daytime, vehicle-mounted),
Eveningtime-M2 60 (vehicle-mounted), Nighttime-M1 60 (roadside camera).
- `counts`: person / car / pole box counts from the C3I YOLO-format labels (pole includes sign posts;
  distant poles are not always annotated). bicycle / bus / tree boxes are kept in boxes.json only.
- `boxes.json`: all boxes in pixel xyxy. `caption` is empty: C3I has no reference captions.
No model in this project was trained on C3I (VLMs: LYNRED; detector: FLIR ADAS).
