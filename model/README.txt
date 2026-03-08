
Driver Behavior Classification Model Export

Files:
- driver_behavior_final_model.keras
- class_names.json
- label_map.json
- best_driver_behavior_model.keras (optional)

Input requirements:
- RGB image
- Resize to 224x224
- Use EfficientNet preprocess_input

Class names:
['other_activities', 'safe_driving', 'talking_phone', 'texting_phone', 'turning']
